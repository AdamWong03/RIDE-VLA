"""Gate 1: does the teacher know more than the student where the student fails?

    python -m opsd.rescue_probe --port 8000 --rollouts RUN/round1/rollouts --library RUN/demos RUN/round1/rollouts \
        --out RUN/round1/rescue.jsonl --repeats 4 --worker 0

From states the student actually reached in episodes it went on to *fail*, restore the
simulator and continue with the remaining step budget under each condition:

* ``student``     no reference (the deployable policy);
* ``teacher``     the same weights with a matched reference (a success of the same task);
* ``wrong_task``  the same weights with a reference from another task.

OPSD is only worth running if ``teacher`` rescues clearly more often than ``student``; if
``wrong_task`` rescues as often as ``teacher``, the gain is not from the reference's content
(arXiv 2608.09228). ROAD-VLA's text references failed exactly this kind of check.

Restoring mid-episode only means something if replay is deterministic: run
``opsd.check_restore`` first.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from opsd import libero_env
from opsd.reference import OnlineReference, ReferenceLibrary
from opsd.store import load_episodes

log = logging.getLogger("opsd.rescue")
CONDITIONS = ("student", "teacher", "wrong_task")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--rollouts", nargs="+", required=True, help="stores holding the student's failed episodes")
    p.add_argument("--library", nargs="+", required=True, help="stores of successful references (demos, rollouts)")
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75],
                   help="restore points, as fractions of the failed episode's queries")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--max-episodes", type=int, default=200)
    p.add_argument("--ref-offset", type=int, default=20)
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--worker", type=int, default=0,
                   help="identifier of this process, used only to name its results file")
    p.add_argument("--claims", default=None, help="directory of claims (default: next to --out)")
    p.add_argument("--claim-ttl", type=float, default=900.0, help="seconds after which a claim is stale")
    p.add_argument("--summarize", action="store_true", help="only print the summary of --out and its workers' files")
    return p.parse_args(argv)


def summarize(paths) -> dict:
    rows = []
    for path in paths:
        rows += [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    table = defaultdict(lambda: [0, 0])
    for row in rows:
        for key in (row["condition"], f"{row['condition']}@{row['fraction']}"):
            table[key][0] += int(row["success"])
            table[key][1] += 1
    return {k: {"rescued": a, "trials": n, "rate": a / n} for k, (a, n) in sorted(table.items())}


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(args.out)
    if args.summarize:
        print(json.dumps(summarize(sorted(out.parent.glob(out.stem + "*.jsonl"))), indent=1))
        return 0
    from openpi_client import websocket_client_policy

    failed = [e for e in load_episodes(args.rollouts) if not e.success and e.has("sim")]
    failed = failed[: args.max_episodes]
    library = ReferenceLibrary.from_roots(args.library)
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    worker_out = out.with_name(f"{out.stem}_w{args.worker:03d}.jsonl")
    worker_out.parent.mkdir(parents=True, exist_ok=True)
    claims = Path(args.claims) if args.claims else out.parent / "claims_rescue"
    claims.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - args.claim_ttl
    for stale in claims.iterdir():
        try:
            if stale.stat().st_mtime < cutoff:
                stale.rmdir()
        except OSError:
            pass

    env, env_key = None, None
    with worker_out.open("a") as sink:
        for episode in failed:
            try:
                (claims / episode.key).mkdir(parents=True)
            except FileExistsError:
                continue  # another worker claimed it
            meta = episode.meta
            if env_key != (meta["suite"], meta["task_id"]):
                if env is not None:
                    env.close()
                task_suite, _ = libero_env.suite_tasks(meta["suite"])
                env = libero_env.make_env(task_suite.get_task(meta["task_id"]), args.seed)
                env_key = (meta["suite"], meta["task_id"])
            budget = libero_env.max_steps_for(meta["suite"])
            for fraction in args.fractions:
                d = int(round(fraction * (episode.length - 1)))
                state, step = np.asarray(episode["sim"][d]), int(episode["step"][d])
                for condition in args.conditions:
                    for trial in range(args.repeats):
                        seed = zlib.crc32(f"{episode.key}/{d}/{condition}/{trial}".encode())
                        reference, tier = None, None
                        if condition != "student":
                            online = OnlineReference(library, meta["prompt"], args.ref_offset,
                                                     np.random.default_rng(seed),
                                                     mode="matched" if condition == "teacher" else "wrong_task",
                                                     group=meta.get("group"))
                            if not online.available:
                                continue
                            reference, tier = online, online.tier
                        result = libero_env.run_episode(env, client, prompt=meta["prompt"], init_state=state,
                                                        settle=False, start_step=step, max_steps=budget,
                                                        replan_steps=args.replan_steps, reference=reference, seed=seed)
                        row = {"key": episode.key, "query": d, "fraction": fraction, "start_step": step,
                               "condition": condition, "trial": trial, "success": result.success,
                               "ref_tier": tier, "suite": meta["suite"], "task_id": meta["task_id"]}
                        sink.write(json.dumps(row) + "\n")
                        sink.flush()
            log.info("%s done", episode.key)
    if env is not None:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
