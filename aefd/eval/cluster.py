"""One policy server per GPU, many environment shards per GPU.

The single-process loop this replaces was measured at 376 instances/hour (140/hour late in a run):
a unit of ten instances took 96 s, of which ~38 s was MuJoCo and rendering stepped *serially*
inside one process, because a lockstep pool batches the policy call but still advances one
environment at a time on one core. A node has 96 cores and eight cards, so the simulator, not the
model, was the bottleneck and it was pinned to one core per card.

This splits the two:

* **server** -- one process per GPU. Holds the model and batches whatever requests have arrived
  into one `sample_actions` call. Every row of that batch already shares the same shapes (fixed
  token length, padded state, fixed image size), so batching costs nothing numerically.
* **shard** -- one process per environment, *no torch*. Builds and steps a LIBERO env, asks the
  server for a chunk every ``replan_steps`` actions, reports unit results. Shards per card turn
  that many serialised environments into that many parallel ones on that many cores.

The evaluation protocol does not move: same unit queue, same per-instance environment, same settle
steps, same action budget, same checkpoint, statistics and input contract. Only the process
topology changes, so a result directory written by either topology is resumable by the other.

Wire format is ``pickle`` over an ``AF_UNIX`` socket: a request is ``(images, state, prompt)`` and
the reply is one ``(horizon, 7)`` float32 chunk.
"""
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

#: How long the server waits for company before a forward. One shard asks for a chunk every
#: ``replan_steps`` steps, i.e. roughly every 150 ms, so a 50 ms window turns eight shards' requests
#: into three or four wide batches instead of eight separate forwards. Measured: a 10 ms window
#: coalesced almost nothing and the whole pipeline ran at 171 instances/hour -- slower than the
#: inline pool it replaced, because one forward per shard request is one forward per five actions.
BATCH_WINDOW_S = 0.050
#: Once this many environment queries are already queued, dispatch immediately instead of waiting
#: out the rest of ``BATCH_WINDOW_S``: past ~16 rows on A100 the forward is already bandwidth-linear.
TARGET_BATCH = 16

#: A shard asks for a chunk every ~150 ms *inside* an episode, but between instances it builds a
#: whole environment (bddl, init state, MuJoCo, texture decode) and says nothing at all, so silence
#: is not evidence that a shard is gone. At 120 s this fired under a 72-shard NFS load and the
#: server exited while a shard was still working: `BrokenPipeError` in `send`, and the job's status
#: went to failed even though every unit had already been written. Fifteen minutes covers an
#: environment build many times over; a shard that is genuinely gone has its claim re-issued by
#: `workqueue.CLAIM_TTL_SECONDS`, so nothing is lost by waiting. Without this a phase server can
#: still outlive its work only when it is blocked inside a half-read request, which no idle timeout
#: reaches anyway.
IDLE_EXIT_S = 900

#: Frame header: a socket is a byte stream, so payloads are length-prefixed.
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
                        print(f"server: no request for {silent:.0f}s with {len(self.clients)} "
                              f"shard(s) still connected, {self.forwards} forwards served; exiting")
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
        # A phase server that finds its queue already drained serves nothing, and that is not a
        # failure: it bound its socket, waited for shards, and every shard went away. Only a
        # server that never saw a client at all reports an error.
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
        while (time.monotonic() < end
               and len(self.pending) < len(self.clients)
               and sum(len(tick) for _, tick in self.pending) < TARGET_BATCH):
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
        """One forward for every environment that any shard is waiting on, sliced back per shard.

        The reply is an array with one row per query in that shard's tick, so a shard that asks for
        K chunks gets K rows in one message instead of K round trips. Rows are counted off the
        flattened batch; keeping per-query tags instead was what made a shard receive a list longer
        than its own request.
        """
        batch, self.pending = self.pending, []
        queries = [query for _, tick in batch for query in tick]
        if self.timing:
            before_policy = time.perf_counter()
            window_start = getattr(self, "window_start", before_policy)
        chunks = self.policy(queries)
        if self.timing:
            after_policy = time.perf_counter()
        offset = 0
        for client, tick in batch:
            reply = np.asarray(chunks[offset: offset + len(tick)], dtype=np.float32)
            offset += len(tick)
            send(client, reply)
        self.served += len(queries)
        self.forwards += 1
        if self.timing:
            self.samples.append((len(queries), before_policy - window_start,
                                 after_policy - before_policy, time.perf_counter() - after_policy))
            if len(self.samples) >= 100:
                self.report_timings()
        if self.forwards % 500 == 0:
            print(f"server: {self.forwards} forwards, {self.served} queries, "
                  f"mean batch {self.served / self.forwards:.2f}", flush=True)


def shard(socket_path: Path, args, units) -> int:
    """Claim units until the queue is empty, one environment at a time, asking the server."""
    from aefd.eval import libero_env
    from aefd.eval.libero_plus import read_tasks, run_unit, standard_tasks

    # LIBERO-plus's Sensor-Noise track draws its motion-blur angles and blur permutations from the
    # global numpy RNG while an episode runs. The official client seeds that RNG once per process and
    # lets the draws run on; seeding per episode would hand every instance the same haze, which is
    # the one thing that track is testing.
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
        tasks_by_suite = {suite: standard_tasks(Path(args.libero_home), suite, args.trials)
                          for suite in args.suites}
        libero_root = Path(args.libero_home)
    else:
        tasks_by_suite = {suite: read_tasks(Path(args.libero_plus), suite) for suite in args.suites}
        libero_root = Path(args.libero_plus)
    for unit in workqueue.pending(Path(args.out), units):
        if timing:
            started = time.perf_counter()
            rpc_s = 0.0
            requests = queries_sent = 0
        rows = run_unit(tasks_by_suite[unit.suite][unit.start - 1: unit.start - 1 + unit.count],
                        policy, suite=unit.suite, libero_plus=libero_root,
                        width=args.envs_per_shard, replan_steps=args.replan_steps,
                        fast_sim=getattr(args, "fast_sim", False),
                        max_steps=getattr(args, "max_steps", 0) or None)
        if timing:
            elapsed = time.perf_counter() - started
            print("shard_timing", json.dumps({
                "unit": unit.name, "episodes": sum(r["total_count"] for r in rows.values()),
                "requests": requests, "queries": queries_sent,
                "rpc_s": rpc_s, "outside_rpc_s": elapsed - rpc_s, "unit_s": elapsed,
            }), flush=True)
        workqueue.report(Path(args.out), unit, rows)
    with contextlib.suppress(Exception):
        sock.close()
    return 0


def connect(socket_path: Path, attempts: int = 600) -> socket.socket:
    """Wait for the server's socket, then connect. A server may still be loading its weights.

    ``attempts`` is 0.5 s apart: the default 600 buys five minutes, which a server that loads a
    3.6b checkpoint from shared storage can need more of when many shards start at once and compete
    for the same NFS. ``--server-wait`` is how a caller buys more; 2026-12-03 a 4-card node with 32
    shards ran out of it and every shard died on a socket that was never wrong, only late.
    """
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

    wanted = getattr(args, "only_tracks", None) if args.bench == "libero_plus" else None
    return plan(args.suites, unit=unit_size(args), counts=counts_for(args),
                tracks=tracks_for(args), wanted=wanted,
                full_tracks=bool(wanted and not args.per_track))


def main(argv: list[str] | None = None) -> int:
    from aefd.eval.libero_plus import parse_args, record_protocol, resolve_input_contract, resolve_performance_options

    argv = list(sys.argv[1:] if argv is None else argv)
    role = argv.pop(0) if argv and argv[0] in ("server", "shard", "all") else "all"
    args = parse_args(argv)
    if role == "all" and args.bench == "both":
        return both(args)
    # Static dry-run counts need neither a simulator checkout nor a generated config.
    # Track-restricted Plus plans still read the checkout's registry.
    needs_registry = args.bench == "libero_plus" and (args.per_track or args.only_tracks)
    if role == "all" and (not args.dry_run or needs_registry):
        # One bench, in this process. `both()` gives each phase child the LIBERO checkout on
        # PYTHONPATH and its own LIBERO_CONFIG_PATH; a single-bench run has no phase child, so
        # without this every shard -- and `planned_units` right here, which imports the benchmark to
        # read task languages -- dies on `ModuleNotFoundError: No module named 'libero'`. Measured
        # 2026-12-03 rerunning one arm's second phase, which the same code had no trouble with
        # inside `both()`.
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
        print(workqueue.summary(workqueue.aggregate(out, args.suites)), flush=True)
        return 0
    if args.dry_run:
        resolve_performance_options(args)
        print(f"graph_batches={args.graph_batches} fast_sim={args.fast_sim}", flush=True)
        total = sum(unit.count for unit in units)
        print(f"{args.bench}: {len(units)} unit(s) over {args.gpus} server(s) x {args.shards} shard(s), "
              f"{total} instances", flush=True)
        for unit in units[:5]:
            print(f"  {unit.name}", flush=True)
        if len(units) > 5:
            print("  ...", flush=True)
        print("remaining:", len(workqueue.missing(out, units)), flush=True)
        return 0

    resolve_input_contract(args)  # the horizon and the state flag come from the checkpoint
    record_protocol(args)
    if not units:
        print("nothing to do: every unit is already reported", flush=True)
        return 0
    return orchestrate(args, units)


def both(args) -> int:
    """Evaluate standard LIBERO and LIBERO-plus in one submission, all cards in each phase.

    The two benchmarks live in different checkouts and each needs its own ``LIBERO_CONFIG_PATH``
    before ``libero`` is imported, so a phase is a child process rather than a loop iteration.
    Standard LIBERO is the anchor -- its published per-suite numbers are the reason to believe this
    client can reproduce a known result at all -- and LIBERO-plus is the measurement.
    """
    status = 0
    # measure first: LIBERO-plus is the result, plain LIBERO only proves the client can reproduce a
    # known number, so an anchor that finishes at the end is more useful than one that blocks it
    for bench in ("libero_plus", "libero"):
        argv = [*passthrough(args, gpus=args.gpus, shards=args.shards), "--bench", bench,
                "--out", str(Path(args.out) / bench)]
        child = dict(os.environ)
        child["PYTHONPATH"] = os.pathsep.join(
            [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")]).strip(":")
        child.update(phase_env(args, bench))
        print(f"== phase {bench}: {Path(args.out) / bench}", flush=True)
        phase_status = subprocess.call([sys.executable, "-m", "aefd.eval.cluster", "all", *argv], env=child)
        if phase_status:
            status = phase_status
            print(f"phase {bench} exited {phase_status}", flush=True)
    return status


def phase_env(args, bench: str) -> dict:
    """PYTHONPATH and a generated ``config.yaml`` for one LIBERO checkout."""
    root = Path(args.libero_home if bench == "libero" else args.libero_plus).resolve()
    config_dir = Path(args.out) / "config" / bench
    config_dir.mkdir(parents=True, exist_ok=True)
    inner = root / "libero" / "libero"
    (config_dir / "config.yaml").write_text(
        f"benchmark_root: {inner}\n"
        f"bddl_files: {inner / 'bddl_files'}\n"
        f"init_states: {inner / 'init_files'}\n"
        f"datasets: {inner / 'datasets'}\n"
        f"assets: {inner / 'assets'}\n")
    return {"LIBERO_CONFIG_PATH": str(config_dir),
            "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]).strip(":")}


@contextlib.contextmanager
def _socket_directory(gpus: int):
    # An AF_UNIX address is limited to about 108 bytes, and the results directory of a task
    # container is already ~100 of them:
    # `/nfs/dataset-ofs-llm-ssd/user/<user>/research/<repo>/runs/<experiment>/libero_plus/runtime/gpu0.sock`.
    # That is what killed the first cluster run -- `bind` raised `AF_UNIX path too long` on every
    # server, every shard then timed out waiting for a socket that was never created, and both
    # phases exited 1 with no episode executed. The sockets are transient, so they live in the
    # process's temp directory, whose path length does not depend on where the results go.
    with tempfile.TemporaryDirectory(prefix="aefd-eval-") as directory:
        if len(os.fsencode(Path(directory) / f"gpu{gpus - 1}.sock")) <= 100:
            yield Path(directory)
            return
    with tempfile.TemporaryDirectory(prefix="aefd-", dir="/tmp") as directory:
        yield Path(directory)


def orchestrate(args, units) -> int:
    runtime = Path(args.out) / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    children: list[subprocess.Popen] = []
    with _socket_directory(args.gpus) as sockets:
        print(f"{args.bench}: {args.gpus} servers + {args.gpus * args.shards} shards, "
              f"{len(units)} units, {sum(unit.count for unit in units)} instances, "
              f"sockets {sockets}", flush=True)
        try:
            for gpu in range(args.gpus):
                address = ["--socket", str(sockets / f"gpu{gpu}.sock")]
                spawn(children, ["server", *address, *passthrough(args, shards=args.shards)],
                      gpu=gpu, log=runtime / f"gpu{gpu}-server.log")
                for index in range(args.shards):
                    spawn(children, ["shard", *address, *passthrough(args)],
                          gpu=gpu, log=runtime / f"gpu{gpu}-shard{index}.log")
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
    """The arguments a child process is started with, taken from the parsed options.

    ``gpus``/``shards`` default to one leaf process. A *phase* child has to keep the real fan-out,
    and getting that wrong is silent: the phase spawned a single server and a single shard, which
    read ``mean batch 1.00`` in the server log and ran one environment at a time -- 181
    instances/hour through an architecture built to run sixty-four.
    """
    kept = ["--ckpt", str(args.ckpt), "--out", str(args.out), "--gpus", str(gpus),
            "--shards", str(shards), "--unit", str(args.unit),
            "--envs-per-shard", str(args.envs_per_shard),
            "--replan-steps", str(args.replan_steps), "--bench", str(args.bench),
            "--suites", *args.suites]
    # no --action-horizon/--max-token-len: every child resolves the input contract from the
    # checkpoint itself, and forwarding the orchestrator's resolved copy made every child die on
    # "unrecognized arguments" after those flags stopped existing
    optional = {"--flow-steps": args.flow_steps,
                "--server-wait": getattr(args, "server_wait", 0),
                "--norm-stats": args.norm_stats, "--max-tasks": args.max_tasks,
                "--per-track": args.per_track, "--trials": args.trials,
                "--max-steps": getattr(args, "max_steps", 0)}
    for flag, value in optional.items():
        if value:  # an empty value is not a flag a child can parse
            kept += [flag, str(value)]
    if getattr(args, "fast_sim", None) is not None:
        kept.append("--fast-sim" if args.fast_sim else "--no-fast-sim")
    if getattr(args, "graph_batches", None) is not None:
        kept += ["--graph-batches", *map(str, args.graph_batches)] if args.graph_batches else ["--no-graphs"]
    if getattr(args, "only_tracks", None):
        kept += ["--only-tracks", *args.only_tracks]
    for flag, attr in (("--dry-run", "dry_run"), ("--report-only", "report_only"),
                       ("--progress", "progress")):
        if getattr(args, attr, False):
            kept.append(flag)
    if args.libero_plus:
        kept += ["--libero-plus", str(args.libero_plus)]
    if args.libero_home:
        kept += ["--libero-home", str(args.libero_home)]
    return kept


def unit_size(args) -> int:
    """Instances per unit. ``--per-track N`` is a coverage pass of N instances per track, so it caps
    the unit as well; the two are the same number in `libero_plus.main` and must stay the same here,
    or `--per-track 1` silently scores `--unit` instances instead of one."""
    return args.per_track or args.unit


def counts_for(args):
    from aefd.eval.libero_plus import INSTANCES, STANDARD_INSTANCES
    table = STANDARD_INSTANCES if args.bench == "libero" else INSTANCES
    return {suite: (args.max_tasks or table[suite]) for suite in args.suites}


def tracks_for(args):
    """One track name per instance, in task order -- what ``plan(tracks=...)`` cuts units by."""
    if args.bench == "libero":
        if not args.per_track:
            return None
        return {suite: [suite] * counts_for(args)[suite] for suite in args.suites}
    if not args.per_track and not getattr(args, "only_tracks", None):
        return None
    from aefd.eval.libero_plus import read_tasks
    return {suite: [task.track for task in read_tasks(Path(args.libero_plus), suite)]
            for suite in args.suites}


def build_policy(args):
    """The batched forward the server answers every shard with."""
    import wand.api  # noqa: F401  must precede torch, see libero_plus.worker

    from aefd.eval.libero_plus import make_policy
    from aefd.model import build_model, model_config

    config = model_config(action_horizon=args.action_horizon,
                          discrete_state_input=bool(args.discrete_state))
    model = build_model(config, args.ckpt, "cuda").eval()
    return make_policy(model, load_stats(args), args)


def load_stats(args):
    from aefd.eval.libero_plus import checkpoint_stats
    from aefd.model import load_norm_stats
    return load_norm_stats(args.norm_stats or checkpoint_stats(args.ckpt))


def spawn(children: list, command: list[str], *, gpu: int, log: Path) -> None:
    child = dict(os.environ)
    child["CUDA_VISIBLE_DEVICES"] = str(gpu)
    child["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    if command[0] == "shard":
        # The controller solves tiny matrices. A thread pool per CPU core in
        # each shard can exhaust a node's process limit before rollout starts.
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            child.setdefault(name, "1")
    with log.open("ab") as handle:
        children.append(subprocess.Popen([sys.executable, "-m", "aefd.eval.cluster", *command],
                                         stdout=handle, stderr=subprocess.STDOUT, env=child))


def wait(children: list) -> int:
    """A shard that dies does not stop the others: its unit is reclaimed by the queue."""
    failed = 0
    for child in children:
        failed += int(child.wait() != 0)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
