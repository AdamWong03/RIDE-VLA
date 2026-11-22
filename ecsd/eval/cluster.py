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
import os
import pickle
import selectors
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ecsd.eval import libero_env, workqueue

#: How long the server waits for company before a forward. One shard asks for a chunk every
#: ``replan_steps`` steps, i.e. roughly every 150 ms, so a 50 ms window turns eight shards' requests
#: into three or four wide batches instead of eight separate forwards. Measured: a 10 ms window
#: coalesced almost nothing and the whole pipeline ran at 171 instances/hour -- slower than the
#: inline pool it replaced, because one forward per shard request is one forward per five actions.
BATCH_WINDOW_S = 0.050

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
        self.expected = shards

    def run(self, socket_path: Path, timeout: float = 24 * 3600) -> int:
        with contextlib.suppress(FileNotFoundError):
            socket_path.unlink()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(socket_path))
        listener.listen(max(self.expected, 1))
        self.selector.register(listener, selectors.EVENT_READ, "listen")
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                self.drain(self.selector.select(timeout=1.0))
                if not self.pending:
                    if not self.clients:
                        break
                    continue
                self.window()
                self.forward()
        finally:
            for client in list(self.clients):
                with contextlib.suppress(Exception):
                    client.close()
            self.selector.close()
            listener.close()
            with contextlib.suppress(FileNotFoundError):
                socket_path.unlink()
        return 0 if self.served else 1

    def drain(self, events) -> None:
        for key, _ in events:
            if key.data == "listen":
                client, _ = key.fileobj.accept()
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
            self.pending.append((key.fileobj, payload))

    def window(self) -> None:
        """Give the other shards a moment so they join this forward instead of queueing behind it."""
        end = time.monotonic() + BATCH_WINDOW_S
        while time.monotonic() < end and len(self.pending) < len(self.clients):
            events = self.selector.select(timeout=max(0.0, end - time.monotonic()))
            if not events:
                return
            self.drain(events)

    def forward(self) -> None:
        batch, self.pending = self.pending, []
        queries = [tuple(payload) for _, payload in batch]
        chunks = self.policy(queries)
        for (client, _), chunk in zip(batch, chunks, strict=True):
            send(client, np.asarray(chunk, dtype=np.float32))
        self.served += len(batch)
        self.forwards = getattr(self, "forwards", 0) + 1
        if self.forwards % 500 == 0:
            print(f"server: {self.forwards} forwards, {self.served} queries, "
                  f"mean batch {self.served / self.forwards:.2f}", flush=True)


def shard(socket_path: Path, args, units) -> int:
    """Claim units until the queue is empty, one environment at a time, asking the server."""
    from ecsd.eval.libero_plus import read_tasks, run_unit, standard_tasks

    sock = connect(socket_path)

    def policy(queries):
        # one environment per shard, so a forward here is always one query; the batching that makes
        # the card worth having happens in the server, across shards
        if len(queries) != 1:
            raise RuntimeError(f"a shard owns one environment, got {len(queries)} queries")
        send(sock, queries[0])
        reply = receive(sock)
        if reply is None:
            raise RuntimeError("policy server closed the connection")
        return np.asarray([reply], dtype=np.float32)

    if args.bench == "libero":
        tasks_by_suite = {suite: standard_tasks(Path(args.libero_home), suite, args.trials)
                          for suite in args.suites}
        libero_root = Path(args.libero_home)
    else:
        tasks_by_suite = {suite: read_tasks(Path(args.libero_plus), suite) for suite in args.suites}
        libero_root = Path(args.libero_plus)
    for unit in workqueue.pending(Path(args.out), units):
        rows = run_unit(tasks_by_suite[unit.suite][unit.start - 1: unit.start - 1 + unit.count],
                        policy, suite=unit.suite, libero_plus=libero_root,
                        envs_per_gpu=1, replan_steps=args.replan_steps,
                        max_steps=budget_for(args, unit.suite))
        workqueue.report(Path(args.out), unit, rows)
    with contextlib.suppress(Exception):
        sock.close()
    return 0


def budget_for(args, suite: str) -> int:
    """One budget per benchmark: LIBERO-plus runs to the simulator's horizon, plain LIBERO to its
    published per-suite cap, because each is being compared against a different table."""
    if args.max_steps:
        return args.max_steps
    return (libero_env.standard_budget(suite) if args.bench == "libero"
            else libero_env.STEP_BUDGET)


def connect(socket_path: Path, attempts: int = 600) -> socket.socket:
    """Wait for the server's socket, then connect. A server may still be loading its weights."""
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


def main(argv: list[str] | None = None) -> int:
    from ecsd.eval.libero_plus import parse_args, plan, record_protocol, resolve_input_contract

    argv = list(sys.argv[1:] if argv is None else argv)
    role = argv.pop(0) if argv and argv[0] in ("server", "shard", "all") else "all"
    args = parse_args(argv)
    resolve_input_contract(args)  # the horizon and the state flag come from the checkpoint
    if role == "all" and args.bench == "both":
        return both(args)
    if role == "server":
        return Server(build_policy(args), args.shards).run(Path(args.socket))
    if role == "shard":
        return shard(Path(args.socket), args, plan(args.suites, unit=args.unit,
                                                  counts=counts_for(args), tracks=tracks_for(args)))
    record_protocol(args)
    units = plan(args.suites, unit=args.unit, counts=counts_for(args), tracks=tracks_for(args))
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
        status = subprocess.call([sys.executable, "-m", "ecsd.eval.cluster", "all", *argv], env=child)
        if status != 0:
            print(f"phase {bench} exited {status}; continuing", flush=True)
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
        f"datasets: {inner / 'datasets'}\n")
    return {"LIBERO_CONFIG_PATH": str(config_dir),
            "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]).strip(":")}


def orchestrate(args, units) -> int:
    runtime = Path(args.out) / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    children: list[subprocess.Popen] = []
    print(f"{args.bench}: {args.gpus} servers + {args.gpus * args.shards} shards, "
          f"{len(units)} units, {sum(unit.count for unit in units)} instances", flush=True)
    try:
        for gpu in range(args.gpus):
            spawn(children, ["server", "--socket", str(runtime / f"gpu{gpu}.sock"),
                             *passthrough(args)], gpu=gpu,
                  log=runtime / f"gpu{gpu}-server.log")
            for index in range(args.shards):
                spawn(children, ["shard", "--socket", str(runtime / f"gpu{gpu}.sock"),
                                 *passthrough(args)], gpu=gpu,
                      log=runtime / f"gpu{gpu}-shard{index}.log")
        return wait(children)
    except KeyboardInterrupt:
        for child in children:
            with contextlib.suppress(Exception):
                child.terminate()
        raise


def passthrough(args, *, gpus: int = 1, shards: int = 1) -> list[str]:
    """The arguments a child process is started with, taken from the parsed options.

    ``gpus``/``shards`` default to one leaf process. A *phase* child has to keep the real fan-out,
    and getting that wrong is silent: the phase spawned a single server and a single shard, which
    read ``mean batch 1.00`` in the server log and ran one environment at a time -- 181
    instances/hour through an architecture built to run sixty-four.
    """
    kept = ["--ckpt", str(args.ckpt), "--out", str(args.out), "--gpus", str(gpus),
            "--shards", str(shards), "--unit", str(args.unit),
            "--replan-steps", str(args.replan_steps), "--bench", str(args.bench),
            "--suites", *args.suites]
    optional = {"--max-steps": args.max_steps, "--action-horizon": args.action_horizon,
                "--max-token-len": args.max_token_len, "--flow-steps": args.flow_steps,
                "--norm_stats": args.norm_stats, "--max-tasks": args.max_tasks,
                "--per-track": args.per_track, "--trials": args.trials}
    for flag, value in optional.items():
        if value:  # a shard that is told `--action-horizon None` cannot parse it
            kept += [flag, str(value)]
    if args.libero_plus:
        kept += ["--libero-plus", str(args.libero_plus)]
    if args.libero_home:
        kept += ["--libero-home", str(args.libero_home)]
    return kept


def counts_for(args):
    from ecsd.eval.libero_plus import INSTANCES, STANDARD_INSTANCES
    table = STANDARD_INSTANCES if args.bench == "libero" else INSTANCES
    return {suite: (args.max_tasks or table[suite]) for suite in args.suites}


def tracks_for(args):
    """One track name per instance, in task order -- what ``plan(tracks=...)`` cuts units by."""
    if not args.per_track:
        return None
    from ecsd.eval.libero_plus import read_tasks
    if args.bench == "libero":
        return {suite: [suite] * counts_for(args)[suite] for suite in args.suites}
    return {suite: [task.track for task in read_tasks(Path(args.libero_plus), suite)]
            for suite in args.suites}


def build_policy(args):
    """The batched forward the server answers every shard with."""
    import wand.api  # noqa: F401  must precede torch, see libero_plus.worker

    from ecsd.eval.libero_plus import make_policy
    from ecsd.model import build_model, model_config

    config = model_config(action_horizon=args.action_horizon,
                          discrete_state_input=bool(getattr(args, "discrete_state", True)))
    model = build_model(config, args.ckpt, "cuda").eval()
    return make_policy(model, load_stats(args), args)


def load_stats(args):
    from ecsd.eval.libero_plus import checkpoint_stats
    from ecsd.model import load_norm_stats
    return load_norm_stats(args.norm_stats or checkpoint_stats(args.ckpt))


def spawn(children: list, command: list[str], *, gpu: int, log: Path) -> None:
    child = dict(os.environ)
    child["CUDA_VISIBLE_DEVICES"] = str(gpu)
    child["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    handle = log.open("ab")
    children.append(subprocess.Popen([sys.executable, "-m", "ecsd.eval.cluster", *command],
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
