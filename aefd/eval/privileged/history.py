"""Bound historical failures for subgroups when only per-work-unit category totals survive."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from aefd.eval.privileged.manifest import TRACKS, describe, write_csv
from aefd.eval.privileged.stats import load_csv


def groups(suite, record, labels):
    category = record["category"]
    uid = f"{suite}-{record['id']:04d}"
    yield "suite", suite
    if category == "Camera Viewpoints":
        _, subtype, _, _ = describe(record["name"], TRACKS[category])
        yield "subtype", subtype
    if category == "Language Instructions":
        r = labels[uid]
        yield "text_only", "GTE right" if r["gte"] == r["canonical"] else "GTE wrong"
        yield "language_level", str(record["difficulty_level"])
    if category == "Objects Layout" and suite == "libero_object":
        yield "object_layout", "level" if "_level" in record["name"] else "add"


def bounds(n, fail, m):
    return max(0, fail - (n - m)), min(m, fail)


def analyze(path, registry, labels):
    counts = defaultdict(Counter)
    seen = set()
    successes = 0
    for file in sorted((path / "results").glob("*_from*.json")):
        block = json.loads(file.read_text())
        suite, start, n = block["suite"], block["start"], block["count"]
        rows = registry[suite][start - 1 : start - 1 + n]
        if (suite, start) in seen or len(rows) != n:
            raise ValueError("Repeated or invalid block")
        seen.update((suite, k) for k in range(start, start + n))
        members = Counter()
        if Counter(r["category"] for r in rows) != {k: v["total_count"] for k, v in block["categories"].items()}:
            raise ValueError("Category mismatch")
        for r in rows:
            for name, value in groups(suite, r, labels):
                members[r["category"], name, value] += 1
        successes += sum(v["success_count"] for v in block["categories"].values())
        for (category, name, value), m in members.items():
            total = block["categories"][category]
            size, success = total["total_count"], total["success_count"]
            lo, hi = bounds(size, size - success, m)
            counts[category, name, value].update(n=m, low=lo, high=hi)
    if len(seen) != 10030:
        raise ValueError("Incomplete experiment")
    print(path.parent.name, successes)
    return counts, successes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plus", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = {r["uid"]: r for r in load_csv(args.docs / "retrieval.csv")}
    registry = json.loads((args.plus / "libero/libero/benchmark/task_classification.json").read_text())
    fm, fs = analyze(args.runs / "eval_k4_fm_ema/libero_plus", registry, labels)
    sd, ss = analyze(args.runs / "eval_cemA_main_ema/libero_plus", registry, labels)
    if fs != 9077 or ss != 9073 or set(fm) != set(sd):
        raise ValueError("Historical mismatch")
    rows = []
    for key in sorted(fm):
        c, g, v = key
        a, b = fm[key], sd[key]
        if a["n"] != b["n"]:
            raise ValueError("Different sizes")
        rows.append(
            {
                "track": c,
                "group": g,
                "value": v,
                "n": a["n"],
                "fm_failed_lo": a["low"],
                "fm_failed_hi": a["high"],
                "sd_failed_lo": b["low"],
                "sd_failed_hi": b["high"],
            }
        )
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
