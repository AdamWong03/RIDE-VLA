"""Batch requests from multiple LIBERO simulator processes on one policy per GPU."""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import selectors
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from aefd.eval import workqueue

# Group asynchronous environment requests for at most one third of a replan interval.
BATCH_WINDOW_S = 0.050
TARGET_BATCH = 16
# Environment construction on shared storage can take minutes between requests.
IDLE_EXIT_S = 900

HEADER = struct.Struct("!I")


def send(sock: socket.socket, payload) -> None:
    body = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(HEADER.pack(len(body)) + body)


def receive(sock: socket.socket):
    """One payload, or ``None`` when the peer closed. Partial reads are handled."""
    head = read_exactly(sock, HEADER.size)
    if head is None:
        return None
    (size,) = HEADER.unpack(head)
    body = read_exactly(sock, size)
    return None if body is None else pickle.loads(body)


def read_exactly(sock: socket.socket, count: int) -> bytes | None:
    chunks, remaining = [], count
    while remaining:
        piece = sock.recv(remaining)
        if not piece:
            return None
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks)


class Server:
    """Batches every shard's request into one policy call, until every shard goes away."""

    def __init__(self, policy, shards: int):
        self.policy = policy
        self.clients: dict[socket.socket, float] = {}
        self.pending: list[tuple[socket.socket, tuple]] = []
        self.selector = selectors.DefaultSelector()
        self.served = 0
        self.forwards = 0
        self.timing = os.environ.get("AEFD_TIMING") == "1"
        self.samples = []
        self.expected = shards
        self.accepted = 0

    def run(self, socket_path: Path, timeout: float = 24 * 3600, *, startup_timeout: float = 300.0) -> int:
        with contextlib.suppress(FileNotFoundError):
            socket_path.unlink()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(socket_path))
        listener.listen(max(self.expected, 1))
        self.selector.register(listener, selectors.EVENT_READ, "listen")
        started = time.monotonic()
        deadline = started + timeout
        try:
            while time.monotonic() < deadline:
                self.drain(self.selector.select(timeout=1.0))
                if not self.pending:
                    if not self.clients:
                        # Shards import LIBERO independently. An empty first poll or a
                        # quick exit from a drained queue can precede the last connection.
                        if self.accepted < self.expected and time.monotonic() < started + startup_timeout:
                            continue
                        break
                    silent = time.monotonic() - max(self.clients.values(), default=0.0)
                    if silent > IDLE_EXIT_S:
                        # Say so, and say how much was served: this exit is what a shard sees as a
                        # broken pipe, and a silent one sent me looking for a failing model.
                        print(
                            f"server: no request for {silent:.0f}s with {len(self.clients)} "
                            f"shard(s) still connected, {self.forwards} forwards served; exiting"
                        )
                        break
                    continue
                if self.timing:
                    self.window_start = time.perf_counter()
                self.window()
                self.forward()
        finally:
            if self.samples:
                self.report_timings()
            for client in list(self.clients):
                with contextlib.suppress(Exception):
                    client.close()
            self.selector.close()
            listener.close()
            with contextlib.suppress(FileNotFoundError):
                socket_path.unlink()
        # A client may connect after the queue has drained and never send a query.
        return 0 if self.accepted else 1

    def drain(self, events) -> None:
        for key, _ in events:
            if key.data == "listen":
                client, _ = key.fileobj.accept()
                self.accepted += 1
                client.setblocking(True)
                self.selector.register(client, selectors.EVENT_READ, "client")
                self.clients[client] = time.monotonic()
                continue
            payload = receive(key.fileobj)
            if payload is None:
                self.selector.unregister(key.fileobj)
                self.clients.pop(key.fileobj, None)
                key.fileobj.close()
                continue
            self.clients[key.fileobj] = time.monotonic()
            # one tick per message, carrying every environment this shard steps in lockstep
            self.pending.append((key.fileobj, [tuple(query) for query in payload]))

    def window(self) -> None:
        """Give the other shards a moment so they join this forward instead of queueing behind it."""
        end = time.monotonic() + BATCH_WINDOW_S
        while (
            time.monotonic() < end
            and len(self.pending) < len(self.clients)
            and sum(len(tick) for _, tick in self.pending) < TARGET_BATCH
        ):
            events = self.selector.select(timeout=max(0.0, end - time.monotonic()))
            if not events:
                return
            self.drain(events)

    def report_timings(self) -> None:
        """Report one window, with policy time and batch frequency grouped by actual rows."""
        grouped = {}
        for size, wait, policy, send_time in self.samples:
            row = grouped.setdefault(size, {"calls": 0, "window_s": 0.0, "policy_s": 0.0, "reply_s": 0.0})
            row["calls"] += 1
            row["window_s"] += wait
            row["policy_s"] += policy
            row["reply_s"] += send_time
        print("server_timing", json.dumps({"through_forward": self.forwards, "by_batch": grouped}), flush=True)
        self.samples.clear()

    def forward(self) -> None:
        """Concatenate all pending rows and return each shard's original slice."""
        batch, self.pending = self.pending, []
        queries = [query for _, tick in batch for query in tick]
        if self.timing:
            before_policy = time.perf_counter()
            window_start = self.window_start
        chunks = self.policy(queries)
        if self.timing:
            after_policy = time.perf_counter()
        offset = 0
        for client, tick in batch:
            reply = np.asarray(chunks[offset : offset + len(tick)], dtype=np.float32)
            offset += len(tick)
            send(client, reply)
        self.served += len(queries)
        self.forwards += 1
        if self.timing:
            self.samples.append(
                (
                    len(queries),
                    before_policy - window_start,
                    after_policy - before_policy,
                    time.perf_counter() - after_policy,
                )
            )
            if len(self.samples) >= 100:
                self.report_timings()
        if self.forwards % 500 == 0:
            print(
                f"server: {self.forwards} forwards, {self.served} queries, "
                f"mean batch {self.served / self.forwards:.2f}",
                flush=True,
            )


def shard(socket_path: Path, args, units) -> int:
    """Claim units until the queue is empty, one environment at a time, asking the server."""
    from aefd.eval import libero_env
    from aefd.eval.libero_plus import read_tasks, run_unit, standard_tasks

    # Each actor saves and restores the simulator RNG across replanning calls.
    np.random.seed(libero_env.SEED)

    sock = connect(socket_path, attempts=int(max(1.0, args.server_wait) / 0.5))

    timing = os.environ.get("AEFD_TIMING") == "1"
    rpc_s = 0.0
    requests = queries_sent = 0

    def policy(queries):
        nonlocal rpc_s, requests, queries_sent
        if timing:
            before = time.perf_counter()
        send(sock, [tuple(query) for query in queries])
        reply = receive(sock)
        if timing:
            rpc_s += time.perf_counter() - before
            requests += 1
            queries_sent += len(queries)
        if reply is None:
            raise RuntimeError("policy server closed the connection")
        reply = np.asarray(reply, dtype=np.float32)
        if len(reply) != len(queries):
            raise RuntimeError(f"asked for {len(queries)} chunks, got {len(reply)}")
        return reply

    if args.bench == "libero":
        tasks_by_suite = {suite: standard_tasks(Path(args.libero_home), suite) for suite in args.suites}
    else:
        tasks_by_suite = {suite: read_tasks(Path(args.libero_plus), suite) for suite in args.suites}
    for unit in workqueue.pending(Path(args.out), units):
        if timing:
            started = time.perf_counter()
            rpc_s = 0.0
            requests = queries_sent = 0
        tasks = tasks_by_suite[unit.suite][unit.start - 1 : unit.start - 1 + unit.count]
        if len(tasks) != unit.count:
            raise RuntimeError(f"benchmark does not cover {unit.name}")
        rows = run_unit(
            tasks,
            policy,
            suite=unit.suite,
            width=args.envs_per_shard,
            replan_steps=args.replan_steps,
            fast_sim=args.fast_sim,
            max_steps=args.max_steps or None,
        )
        if timing:
            elapsed = time.perf_counter() - started
            print(
                "shard_timing",
                json.dumps(
                    {
                        "unit": unit.name,
                        "episodes": sum(r["total_count"] for r in rows.values()),
                        "requests": requests,
                        "queries": queries_sent,
                        "rpc_s": rpc_s,
                        "outside_rpc_s": elapsed - rpc_s,
                        "unit_s": elapsed,
                    }
                ),
                flush=True,
            )
        workqueue.report(Path(args.out), unit, rows)
    with contextlib.suppress(Exception):
        sock.close()
    return 0


def connect(socket_path: Path, attempts: int = 600) -> socket.socket:
    """Wait in half-second intervals for the GPU server to load its checkpoint and bind."""
    last = None
    for _ in range(attempts):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(str(socket_path))
            return sock
        except OSError as error:  # not listening yet
            last = error
            sock.close()
            time.sleep(0.5)
    raise RuntimeError(f"policy server never appeared at {socket_path}: {last}")


def planned_units(args):
    from aefd.eval.libero_plus import plan

    wanted = args.only_tracks if args.bench == "libero_plus" else None
    return plan(
        args.suites,
        unit=args.per_track or args.unit,
        counts=counts_for(args),
        tracks=tracks_for(args),
        wanted=wanted,
        full_tracks=bool(wanted and not args.per_track),
    )


def main(argv: list[str] | None = None) -> int:
    from aefd.eval.libero_plus import parse_args, record_protocol, resolve_input_contract

    argv = list(sys.argv[1:] if argv is None else argv)
    role = argv.pop(0) if argv and argv[0] in ("server", "shard", "all") else "all"
    args = parse_args(argv)
    if role == "all" and args.bench == "both":
        return both(args)
    # Static dry-run counts need neither a simulator checkout nor a generated config.
    # Track-restricted Plus plans still read the checkout's registry.
    needs_registry = args.bench == "libero_plus" and (args.per_track or args.only_tracks)
    if role == "all" and (not args.dry_run or needs_registry):
        os.environ.update(phase_env(args, args.bench))
    if role == "server":
        resolve_input_contract(args)
        return Server(build_policy(args), args.shards).run(Path(args.socket), startup_timeout=args.server_wait)
    if role == "shard":
        resolve_input_contract(args)
        return shard(Path(args.socket), args, planned_units(args))

    units = planned_units(args)
    out = Path(args.out)
    if args.progress:
        print(workqueue.progress(out, units), flush=True)
        return 0
    if args.report_only:
        if not all(workqueue.finished(out, unit) for unit in units):
            raise ValueError("incomplete evaluation, use --progress for partial counts")
        print(workqueue.summary(workqueue.aggregate(out, args.suites)), flush=True)
        return 0
    if args.dry_run:
        print(f"graph_batches={args.graph_batches} fast_sim={args.fast_sim}", flush=True)
        total = sum(unit.count for unit in units)
        print(
            f"{args.bench}: {len(units)} unit(s) over {args.gpus} server(s) x {args.shards} shard(s), "
            f"{total} instances",
            flush=True,
        )
        for unit in units[:5]:
            print(f"  {unit.name}", flush=True)
        if len(units) > 5:
            print("  ...", flush=True)
        print("remaining:", len(workqueue.missing(out, units)), flush=True)
        return 0

    record_protocol(args, resolve_input_contract(args))
    remaining = [unit for unit in units if not workqueue.finished(out, unit)]
    if not remaining:
        print("all units reported", flush=True)
        return 0
    status = orchestrate(args, remaining)
    incomplete = sum(not workqueue.finished(out, unit) for unit in remaining)
    if incomplete:
        print(f"{incomplete} unreported evaluation blocks", flush=True)
        return 1
    return status


def both(args) -> int:
    """Each LIBERO package must be imported in a separate process."""
    status = 0
    for bench in ("libero_plus", "libero"):
        argv = [
            *passthrough(args, gpus=args.gpus, shards=args.shards),
            "--bench",
            bench,
            "--out",
            str(Path(args.out) / bench),
        ]
        child = dict(os.environ)
        child["PYTHONPATH"] = os.pathsep.join(
            [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")]
        ).strip(":")
        if not args.dry_run or args.per_track or args.only_tracks:
            child.update(phase_env(args, bench))
        print(f"== phase {bench}: {Path(args.out) / bench}", flush=True)
        phase_status = subprocess.call([sys.executable, "-m", "aefd.eval.cluster", "all", *argv], env=child)
        if phase_status:
            status = phase_status
            print(f"phase {bench} exited {phase_status}", flush=True)
    return status


def phase_env(args, bench: str) -> dict:
    """PYTHONPATH and a generated ``config.yaml`` for one LIBERO checkout."""
    from aefd.eval.libero_env import environment

    root = Path(args.libero_home if bench == "libero" else args.libero_plus).resolve()
    return environment(root, Path(args.out) / "config" / bench, os.environ.get("PYTHONPATH", ""))


@contextlib.contextmanager
def _socket_directory():
    # A Unix socket address must fit in 108 bytes regardless of the length of NFS and TMPDIR paths.
    with tempfile.TemporaryDirectory(prefix="aefd-eval-", dir="/tmp") as directory:
        yield Path(directory)


def orchestrate(args, units) -> int:
    runtime = Path(args.out) / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    children: list[subprocess.Popen] = []
    with _socket_directory() as sockets:
        print(
            f"{args.bench}: {args.gpus} servers + {args.gpus * args.shards} shards, "
            f"{len(units)} units, {sum(unit.count for unit in units)} instances, "
            f"sockets {sockets}",
            flush=True,
        )
        try:
            for gpu in range(args.gpus):
                address = ["--socket", str(sockets / f"gpu{gpu}.sock")]
                spawn(
                    children,
                    ["server", *address, *passthrough(args, shards=args.shards)],
                    gpu=gpu,
                    log=runtime / f"gpu{gpu}-server.log",
                )
                for index in range(args.shards):
                    spawn(
                        children,
                        ["shard", *address, *passthrough(args)],
                        gpu=gpu,
                        log=runtime / f"gpu{gpu}-shard{index}.log",
                    )
            return wait(children)
        finally:
            # This also covers a partial launch, an interrupt and SIGTERM.
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def passthrough(args, *, gpus: int = 1, shards: int = 1) -> list[str]:
    """Pass the same evaluation protocol to each phase, server and shard."""
    kept = [
        "--ckpt",
        str(args.ckpt),
        "--out",
        str(args.out),
        "--gpus",
        str(gpus),
        "--shards",
        str(shards),
        "--unit",
        str(args.unit),
        "--envs-per-shard",
        str(args.envs_per_shard),
        "--replan-steps",
        str(args.replan_steps),
        "--bench",
        str(args.bench),
        "--suites",
        *args.suites,
    ]
    kept += [
        "--server-wait",
        str(args.server_wait),
        "--max-steps",
        str(args.max_steps),
        "--max-tasks",
        str(args.max_tasks),
        "--fast-sim" if args.fast_sim else "--no-fast-sim",
    ]
    kept += ["--graph-batches", *map(str, args.graph_batches)] if args.graph_batches else ["--no-graphs"]
    if args.per_track:
        kept += ["--per-track", str(args.per_track)]
    if args.only_tracks:
        kept += ["--only-tracks", *args.only_tracks]
    if args.dry_run:
        kept.append("--dry-run")
    if args.report_only:
        kept.append("--report-only")
    if args.progress:
        kept.append("--progress")
    if args.libero_plus:
        kept += ["--libero-plus", str(args.libero_plus)]
    if args.libero_home:
        kept += ["--libero-home", str(args.libero_home)]
    return kept


def counts_for(args):
    from aefd.eval.libero_plus import INSTANCES, STANDARD_INSTANCES

    table = STANDARD_INSTANCES if args.bench == "libero" else INSTANCES
    if any(args.max_tasks > table[suite] for suite in args.suites):
        raise ValueError("--max-tasks exceeds the number of instances in a selected suite")
    return {suite: args.max_tasks or table[suite] for suite in args.suites}


def tracks_for(args):
    """One track name per instance, in task order -- what ``plan(tracks=...)`` cuts units by."""
    if args.bench == "libero":
        if not args.per_track:
            return None
        return {suite: [suite] * counts_for(args)[suite] for suite in args.suites}
    if not args.per_track and not args.only_tracks:
        return None
    from aefd.eval.libero_plus import read_tasks

    return {suite: [task.track for task in read_tasks(Path(args.libero_plus), suite)] for suite in args.suites}


def build_policy(args):
    """The batched forward the server answers every shard with."""
    from openpi.shared import normalize

    from aefd.eval.libero_plus import make_policy
    from aefd.model import build_model
    from aefd.recipe import STATS

    checkpoint = Path(args.ckpt)
    model = build_model(checkpoint, "cuda").eval()
    return make_policy(model, normalize.load((checkpoint / STATS).parent), args.graph_batches)


def spawn(children: list, command: list[str], *, gpu: int, log: Path) -> None:
    child = dict(os.environ)
    # CUDA indexes into the visible list. EGL enumerates physical devices independently.
    visible = child.get("CUDA_VISIBLE_DEVICES")
    device = str(gpu) if visible is None else visible.split(",")[gpu].strip()
    child["CUDA_VISIBLE_DEVICES"] = device
    child["MUJOCO_EGL_DEVICE_ID"] = device if device.isdecimal() else str(gpu)
    if command[0] == "shard":
        # The controller solves tiny matrices. A thread pool per CPU core in
        # each shard can exhaust a node's process limit before rollout starts.
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            child.setdefault(name, "1")
    with log.open("ab") as handle:
        children.append(
            subprocess.Popen(
                [sys.executable, "-m", "aefd.eval.cluster", *command],
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=child,
            )
        )


def wait(children: list) -> int:
    """A shard that dies does not stop the others: its unit is reclaimed by the queue."""
    failed = 0
    for child in children:
        failed += int(child.wait() != 0)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
