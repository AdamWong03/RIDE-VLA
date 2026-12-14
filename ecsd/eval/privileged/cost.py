"""Account for actual jobs and restarts, counting only completed episode units in each invocation."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

from ecsd.eval.privileged.manifest import write_csv


def match(text, pattern):
    result = re.findall(pattern, text, re.M)
    if len(result) != 1:
        raise ValueError(f"Expected one match of {pattern!r}, got {len(result)}")
    return result[0]


def job(path, pins):
    text = path.read_text()
    if not text.startswith("planned ") or not re.search(r"^complete \d+ wall_seconds", text, re.M):
        return None
    header = text.splitlines()[0]
    phase, split, seed = match(header, r"phase='(\w+)', split='(\w+)', seed=(\d+)")
    model, views = match(header, r"model='(\w+)', views=(\[[^\]]+\])")
    gpu, workers = match(header, r"gpu=(\d+), workers=(\d+)")
    total, missing = map(int, match(header, r"total (\d+) missing (\d+)"))
    completed, seconds = match(text, r"^complete (\d+) wall_seconds ([\d.]+)")
    episodes = re.findall(r"^episode \d+ \w+ \w+ \S+ \w+ (\d+) [\d.]+$", text, re.M)
    if total != int(completed) or missing != len(episodes):
        raise ValueError(f"Check episode accounting in {path}")
    loaded = re.findall(r"^loading \w+ (\w+)$", text, re.M)
    if loaded != [pins[model]["sha256"]]:
        raise ValueError("Wrong weights")
    return {
        "job": path.stem,
        "study": phase,
        "split": split,
        "seed": seed,
        "model": model,
        "views": " ".join(ast.literal_eval(views)),
        "gpu": gpu,
        "workers": workers,
        "graph": int("graph=True" in header),
        "query_rgb": int("query_rgb=True" in header),
        "episodes": missing,
        "steps_including_replay": sum(int(x) for x in episodes),
        "queries": match(text, r"^served (\d+) queries"),
        "load_check_s": match(text, r"^ready \w+ ([\d.]+) s"),
        "wall_s": seconds,
        "sampler_check": match(text, r"^order and padding checks (\w+)$"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads((args.docs / "weights.json").read_text())
    runs = []
    signatures = {}
    for path in sorted((args.root / "logs").glob("*.log")):
        result = job(path, pins)
        if result is None:
            continue
        signature = result["sampler_check"]
        if signature != signatures.setdefault(result["model"], signature):
            raise ValueError("Inconsistent sampler check")
        runs.append(result)
    write_csv(args.docs / "cost.csv", runs)
    print({k: sum(float(x[k]) for x in runs) for k in ("episodes", "queries", "steps_including_replay", "wall_s")})


if __name__ == "__main__":
    main()
