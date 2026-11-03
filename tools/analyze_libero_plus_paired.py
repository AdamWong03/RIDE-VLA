#!/usr/bin/env python
"""Paired per-task comparison of two LIBERO-plus eval runs.

Both `scripts/eval_libero_plus.sh` runs cover the same 10030 tasks with the same seed and
the same initial states, so the pooled success rate throws away the pairing. This script
recovers the per-task outcomes from the shard logs, checks them against the shard JSONs,
and reports the paired (McNemar) view: per suite, per perturbation category, and pooled.

    python tools/analyze_libero_plus_paired.py \
        --a <run>/results/libero_plus/logs/<ckpt dir>   # treatment
        --b <run>/results/libero_plus/logs/<ckpt dir>   # baseline

`--a` is the arm being judged: a positive delta means A wins.

How the per-task vector is built
--------------------------------
Each shard log prints `Task: <instruction>` before the episodes of one task and
`Current task success rate: <x>` after them (x is 0/1 with the benchmark's 1 trial per
task). Tasks inside a shard are contiguous from `--task-start`, so the k-th parsed outcome
is task `task_start + k`. The task id is also what `task_classification.json` keys on,
which is how a task gets its perturbation category.

Two independent consistency checks are run before any number is printed:
  * every shard JSON's per-category `total_count` must equal the category census of
    `task_classification.json` over that shard's id range;
  * the parsed outcomes must cover every benchmark task exactly once (no gaps).

Exit code is 1 if either check fails, so a silent protocol change cannot produce a table.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys
from math import comb

TASK_LINE = re.compile(r"^Task: ")
SUCCESS_LINE = re.compile(r"Current task success rate: ([\d.]+)")
SUITE_NAMES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def parse_shard_log(path: str) -> tuple[str, int, list[int]]:
    """-> (suite, task_start, [0/1 per task in order])."""
    base = os.path.basename(path)
    suite, _, start = base.partition("_from")
    if not start:
        raise SystemExit(f"{base}: shard log without _from<N> in the name; not a sharded run")
    start_id = int(start.split(".")[0])
    outcomes: list[int] = []
    armed = False
    for line in open(path, errors="replace"):
        if TASK_LINE.match(line):
            armed = True
            continue
        m = SUCCESS_LINE.search(line)
        if m and armed:
            outcomes.append(1 if float(m.group(1)) >= 0.5 else 0)
            armed = False
    return suite, start_id, outcomes


def load_run(log_dir: str, cat: dict[str, dict[int, str]]) -> dict[str, dict[int, int]]:
    """Per-suite {task_id: 0/1} plus the two consistency checks."""
    per_suite: dict[str, dict[int, int]] = collections.defaultdict(dict)
    logs = [p for p in sorted(glob.glob(os.path.join(log_dir, "*.log")))
            if not os.path.basename(p).startswith("server_")]
    if not logs:
        raise SystemExit(f"{log_dir}: no shard logs")
    for path in logs:
        suite, start, outcomes = parse_shard_log(path)
        if not outcomes:
            continue
        for k, ok in enumerate(outcomes):
            task = start + k
            if task in per_suite[suite]:
                raise SystemExit(f"{log_dir}: task {suite}#{task} covered twice "
                                 f"({os.path.basename(path)})")
            per_suite[suite][task] = ok

    # check 1: parsed coverage == benchmark size
    for suite in SUITE_NAMES:
        want = len(cat[suite])
        got = len(per_suite[suite])
        if got != want:
            raise SystemExit(f"{log_dir}: {suite} parsed {got} tasks, benchmark has {want}")

    # check 2: every shard JSON's category census matches the id->category map
    checked = 0
    for path in sorted(glob.glob(os.path.join(log_dir, "*.json"))):
        base = os.path.basename(path)[:-5]
        suite, sep, start = base.partition("_from")
        start_id = int(start) if sep else 1
        payload = json.load(open(path))
        n = sum(c["total_count"] for c in payload.values())
        pred = collections.Counter(cat[suite][i] for i in range(start_id, start_id + n))
        actual = {k: v["total_count"] for k, v in payload.items()}
        if dict(pred) != actual:
            raise SystemExit(f"{path}: category census mismatch {dict(pred)} != {actual}")
        checked += 1
    print(f"{log_dir}: {len(logs)} log(s), {checked} json(s), "
          f"{sum(len(v) for v in per_suite.values())} tasks, checks passed")
    return per_suite


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p for b discordant pairs one way, c the other."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True, help="log dir of the treatment run")
    ap.add_argument("--b", required=True, help="log dir of the baseline run")
    ap.add_argument("--classification", default=None,
                    help="task_classification.json (default: $LIBERO_PLUS_HOME/libero/"
                         "libero/benchmark/task_classification.json)")
    args = ap.parse_args()

    path = args.classification
    if not path:
        home = os.environ.get("LIBERO_PLUS_HOME")
        if not home:
            raise SystemExit("set LIBERO_PLUS_HOME or pass --classification")
        path = os.path.join(home, "libero", "libero", "benchmark", "task_classification.json")
    raw = json.load(open(path))
    cat = {s: {t["id"]: t["category"] for t in v} for s, v in raw.items()}

    a = load_run(args.a, cat)
    b = load_run(args.b, cat)

    def table(label: str, keys: list[tuple[str, int]]):
        n = len(keys)
        sa = sum(a[s][i] for s, i in keys)
        sb = sum(b[s][i] for s, i in keys)
        only_a = sum(1 for s, i in keys if a[s][i] and not b[s][i])
        only_b = sum(1 for s, i in keys if b[s][i] and not a[s][i])
        print(f"{label:<40}{sa / n * 100:6.1f}%{sb / n * 100:6.1f}%{n:>7}"
              f"{(sa - sb) / n * 100:+8.2f}{only_a:>7}{only_b:>8}{mcnemar(only_a, only_b):>9.3f}")
        return sa - sb, n

    print(f"\n{'A':<40}{'A%':>7}{'B%':>7}{'n':>7}{'delta':>8}{'A only':>7}{'B only':>8}{'p':>9}")
    print(f"A = {args.a}\nB = {args.b}\n")

    for suite in SUITE_NAMES:
        keys = [(suite, i) for i in sorted(a[suite])]
        table(suite, keys)
        by_cat: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
        for k in keys:
            by_cat[cat[suite][k[1]]].append(k)
        for category in sorted(by_cat, key=lambda c: -len(by_cat[c])):
            table("  " + category, by_cat[category])

    print()
    pooled = [(s, i) for s in SUITE_NAMES for i in sorted(a[s])]
    table("ALL FOUR (pooled)", pooled)

    print()
    by_cat: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for k in pooled:
        by_cat[cat[k[0]][k[1]]].append(k)
    for category in sorted(by_cat, key=lambda c: -len(by_cat[c])):
        table("  " + category, by_cat[category])
    return 0


if __name__ == "__main__":
    sys.exit(main())
