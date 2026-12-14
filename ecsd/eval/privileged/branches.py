"""Select outcome-conditioned branches deterministically before seeing any continuation."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

from ecsd.eval.privileged.manifest import SEED, read, write_csv
from ecsd.eval.privileged.rollout import result_file
from ecsd.eval.privileged.run import directory


def indices(n: int) -> list[int]:
    if n < 1:
        raise ValueError(n)
    return sorted({min(n - 1, k * n // 3) for k in (1, 2)})


def select(rows: list[dict], results: dict, cap: int = 40) -> list[dict]:
    successes = defaultdict(deque)
    failed = Counter()
    selected = []
    for r in rows:
        if results[r["uid"]]["success"]:
            successes[r["track"], r["suite"], r["task"]].append(r)
    for r in rows:
        if results[r["uid"]]["success"] or failed[r["track"]] >= cap:
            continue
        failed[r["track"]] += 1
        matched = successes[r["track"], r["suite"], r["task"]]
        pair = [r]
        if matched:
            pair.append(matched.popleft())
        for member in pair:
            uid = member["uid"]
            n = results[uid]["replans"]
            for j in indices(n):
                selected.append(
                    {
                        "uid": uid,
                        "branch": j,
                        "track": member["track"],
                        "suite": member["suite"],
                        "task": member["task"],
                        "match_to": r["uid"],
                        "replans": n,
                        "original_success": int(results[uid]["success"]),
                    }
                )
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--split", default="primary")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for r in read(args.docs / "manifest.csv") if r["split"] == args.split]
    source = directory(args.root, "e1", args.split, args.seed, "fm30", "p")
    results = {r["uid"]: json.loads(result_file(source, r, None).read_text()) for r in rows}
    if not all(
        uid == rec["uid"] and rec["model"] == "fm30" and rec["view"] == "p" and rec["seed"] == args.seed
        for uid, rec in results.items()
    ):
        raise ValueError("Wrong source")
    selected = select(rows, results)
    if not selected:
        raise ValueError("No failure to investigate")
    write_csv(args.out, selected)
    print("branches", Counter((r["track"], r["original_success"]) for r in selected))


if __name__ == "__main__":
    main()
