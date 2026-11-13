"""Grouped rollouts (training data) and evaluation, against a policy server.

    # training data: G rollouts per start, flow paths recorded
    python -m opsd.collect --port 8000 --out RUN/round1/rollouts --round 1 --group-size 8 \
        --suites libero_spatial libero_object libero_goal libero_10 --init-ids 0-49

    # evaluation (official protocol: 50 trials per task = the 50 LIBERO initial states)
    python -m opsd.collect --port 8000 --eval --results RUN/eval/round1.jsonl --suites libero_spatial

Every process walks the same work list in (suite, task, initial state) order and *claims* the
next free episode by creating a directory named after it: ``mkdir`` is atomic, so no scheduler is
needed and an actor that finishes its episodes early simply takes more. The walk order keeps each
actor on a few tasks, so its simulator stays warm. ``--worker`` only names the results file, so
that concurrent processes never append to the same file.

A *group* is G episodes from one LIBERO initial state, the same state, differing only in the
policy's flow noise -- GRPO's sampling unit. Its successes are the references for its
failures (``reference.py``), and a GRPO baseline would consume exactly the same groups.

``--mode teacher`` runs the reference-conditioned teacher instead (references from
``--library``): the teacher's own success rate, used by the rescue probe and as a ceiling.

Resumable: an episode whose directory (or, with ``--eval``, whose result line) exists is skipped.
numpy + libero + openpi_client only.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import zlib
from pathlib import Path

import numpy as np

from opsd import libero_env
from opsd.reference import OnlineReference, ReferenceLibrary
from opsd.store import Episode, episode_exists, write_episode

log = logging.getLogger("opsd.collect")


def parse_ids(spec: str | None, n: int) -> list[int]:
    """``"0-49"``, ``"0,3,7"``, ``"5"`` (first five) or ``None`` (all ``n``)."""
    if spec is None:
        return list(range(n))
    if "-" in spec:
        lo, hi = spec.split("-")
        return [i for i in range(int(lo), int(hi) + 1) if i < n]
    if "," in spec:
        return [int(i) for i in spec.split(",") if int(i) < n]
    return list(range(min(int(spec), n)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--task-ids", default=None)
    p.add_argument("--init-ids", default=None, help="initial-state ids per task (default all)")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--mode", choices=("student", "teacher"), default="student")
    p.add_argument("--library", nargs="*", default=[], help="reference stores for --mode teacher")
    p.add_argument("--ref-mode", choices=("matched", "wrong_task"), default="matched")
    p.add_argument("--ref-offset", type=int, default=20)
    p.add_argument("--eval", action="store_true", help="1 episode per initial state, nothing recorded")
    p.add_argument("--out", default=None, help="episode store (required unless --eval)")
    p.add_argument("--results", default=None, help="jsonl of per-episode outcomes (default: <out>/results.jsonl)")
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=7, help="env seed, as the official client")
    p.add_argument("--worker", type=int, default=0,
                   help="identifier of this process, used only to name its results file")
    p.add_argument("--claims", default=None, help="directory of claims (default: next to the results)")
    p.add_argument("--claim-ttl", type=float, default=900.0,
                   help="seconds after which a claim is stale (an episode takes under a minute; a claim "
                        "that old belongs to an actor that died)")
    return p.parse_args(argv)


def work_items(args) -> list[tuple[str, int, int]]:
    items = []
    for suite in args.suites:
        task_suite, n_tasks = libero_env.suite_tasks(suite)
        for task_id in parse_ids(args.task_ids, n_tasks):
            n_init = len(task_suite.get_task_init_states(task_id))
            for init_id in parse_ids(args.init_ids, n_init):
                items.append((suite, task_id, init_id))
    return items


def episode_key(args, suite: str, task_id: int, init_id: int, g: int) -> str:
    tag = "eval" if args.eval else args.mode
    return f"r{args.round}_{tag}_{suite}_t{task_id:02d}_i{init_id:02d}_g{g:02d}"


def prune_claims(claims: Path, ttl: float) -> None:
    """Drop stale claims: one episode takes under a minute, so an old claim is a dead actor."""
    cutoff = time.time() - ttl
    for path in claims.iterdir():
        try:
            if path.stat().st_mtime < cutoff:
                path.rmdir()
        except OSError:
            pass


def done_keys(results: Path) -> set[str]:
    """Keys in any of this run's results files (one per worker)."""
    paths = sorted(results.parent.glob(f"{results.stem}_w*.jsonl"))
    keys = set()
    for path in paths:
        if path.exists():
            keys |= {json.loads(line)["key"] for line in path.read_text().splitlines() if line.strip()}
    return keys


def main(argv=None) -> int:
    from openpi_client import websocket_client_policy

    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not args.eval and not args.out:
        raise SystemExit("--out is required unless --eval")
    # one results file per worker: concurrent appends to one file are not safe on network filesystems
    results = Path(args.results) if args.results else Path(args.out) / "results.jsonl"
    results = results.with_name(f"{results.stem}_w{args.worker:03d}.jsonl")
    results.parent.mkdir(parents=True, exist_ok=True)
    finished = done_keys(results)
    claims = Path(args.claims) if args.claims else results.parent / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    prune_claims(claims, args.claim_ttl)
    group_size = 1 if args.eval else args.group_size
    record = not args.eval
    record_path = record and args.mode == "student"

    library = ReferenceLibrary.from_roots(args.library) if args.mode == "teacher" else None
    if library is not None and not len(library):
        raise SystemExit("--mode teacher needs successful trajectories in --library")
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    server = client.get_server_metadata()
    log.info("server: %s", server)

    envs: dict[tuple[str, int], tuple] = {}
    with results.open("a") as sink:
        for suite, task_id, init_id in work_items(args):
            key0 = (suite, task_id)
            if key0 not in envs:
                for env, *_ in envs.values():
                    env.close()
                envs.clear()
                task_suite, _ = libero_env.suite_tasks(suite)
                task = task_suite.get_task(task_id)
                envs[key0] = (libero_env.make_env(task, args.seed), task.language,
                              task_suite.get_task_init_states(task_id))
            env, prompt, init_states = envs[key0]
            group = f"r{args.round}/{suite}/{task_id}/{init_id}"
            for g in range(group_size):
                key = episode_key(args, suite, task_id, init_id, g)
                if key in finished or (record and episode_exists(args.out, key)):
                    continue
                try:
                    (claims / key).mkdir(parents=True)
                except FileExistsError:
                    continue  # another worker claimed it
                seed = zlib.crc32(key.encode())
                reference = None
                ref_meta = {}
                if library is not None:
                    online = OnlineReference(library, prompt, args.ref_offset, np.random.default_rng(seed),
                                             mode=args.ref_mode, group=None)
                    if not online.available:
                        log.warning("no reference for %r; skipping %s", prompt, key)
                        continue
                    reference = online
                    ref_meta = {"ref_key": online.reference.key, "ref_tier": online.tier}
                started = time.time()
                ep = libero_env.run_episode(env, client, prompt=prompt, init_state=init_states[init_id],
                                            max_steps=libero_env.max_steps_for(suite), replan_steps=args.replan_steps,
                                            record=record, record_path=record_path, reference=reference, seed=seed)
                meta = {"key": key, "round": args.round, "suite": suite, "task_id": task_id, "init_id": init_id,
                        "group": group, "g": g, "prompt": prompt, "success": ep.success, "steps": ep.steps,
                        "source": "rollout", "mode": "eval" if args.eval else args.mode,
                        "ref_mode": args.ref_mode if library is not None else None,
                        "norm_digest": server.get("norm_digest"), "ckpt": server.get("ckpt"),
                        "replan_steps": args.replan_steps, "seed": seed, **ref_meta}
                if record:
                    arrays = ep.arrays()
                    meta["num_frames"] = int(len(arrays["step"]))
                    write_episode(args.out, Episode(meta=meta, arrays=arrays))
                sink.write(json.dumps({**meta, "seconds": round(time.time() - started, 1)}) + "\n")
                sink.flush()
                log.info("%s success=%s steps=%d", key, ep.success, ep.steps)
    for env, *_ in envs.values():
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
