"""Account for actual jobs and restarts, counting only completed episode units in each invocation."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

from ecsd.eval.privileged.manifest import write_csv
from ecsd.eval.privileged.rollout import CHANNELS, TRANSFER


def match(text, pattern):
    result = re.findall(pattern, text, re.M)
    if len(result) != 1:
        raise ValueError(f"Expected one match of {pattern!r}, got {len(result)}")
    return result[0]


def job(path, pins):
    text = path.read_text()
    interrupted = "_incomplete_" in path.stem
    if not text.startswith("planned ") or not (interrupted or re.search(r"^complete \d+ wall_seconds", text, re.M)):
        return None
    header = text.splitlines()[0]
    phase, split, seed = match(header, r"phase='(\w+)', split='(\w+)', seed=(\d+)")
    model, views = match(header, r"model='(\w+)', views=(\[[^\]]+\])")
    gpu, workers = match(header, r"gpu=(\d+), workers=(\d+)")
    total, missing = map(int, match(header, r"total (\d+) missing (\d+)"))
    episodes = re.findall(r"^episode \d+ \w+ (\w+) \S+ (\w+) (\d+) [\d.]+$", text, re.M)
    views = ast.literal_eval(views)
    dual = views[0] in TRANSFER
    saved_queries = sum(
        ((int(steps) + 4) // 5 - (0 if branch == "None" else int(branch)))
        * (3 if dual else 2 if view in CHANNELS else 1)
        for view, branch, steps in episodes
    )
    if interrupted:
        status = path.with_suffix(".exit")
        terminated = status.is_file() and status.read_text().strip() == "143"
        if len(episodes) > missing or re.search(r"^complete ", text, re.M) or not (terminated or "Traceback" in text):
            raise ValueError(f"Not an interrupted worker log: {path}")
        seconds, queries = None, saved_queries
    else:
        completed, seconds = match(text, r"^complete (\d+) wall_seconds ([\d.]+)")
        queries = int(match(text, r"^served (\d+) queries"))
        if total != int(completed) or missing != len(episodes) or queries < saved_queries:
            raise ValueError(f"Check episode accounting in {path}")
    loaded = re.findall(r"^loading (\w+) (\w+)$", text, re.M)
    names = [model, "fm20"] if dual else [model]
    if loaded != [(name, pins[name]["sha256"]) for name in names]:
        raise ValueError("Wrong weights")
    times = re.findall(r"^ready (\w+) ([\d.]+) s", text, re.M)
    signatures = re.findall(r"^order and padding checks (\w+)$", text, re.M)
    if [x[0] for x in times] != names or len(signatures) != len(names):
        raise ValueError("Missing sampler checks")
    return {
        "job": path.stem,
        "study": phase,
        "split": split,
        "seed": seed,
        "model": model,
        "views": " ".join(views),
        "gpu": gpu,
        "workers": workers,
        "graph": int("graph=True" in header),
        "query_rgb": int("query_rgb=True" in header),
        "state_swap_checked": int(text.count("state-only substitution identical 4") == len(names)),
        "interrupted": int(interrupted),
        "render_retries": len(re.findall("^retry render ", text, re.M)),
        "episodes": len(episodes),
        "steps_including_replay": sum(int(x) for _, _, x in episodes),
        "queries": queries,
        "saved_queries": saved_queries,
        "load_check_s": round(sum(float(t) for _, t in times), 2),
        "wall_s": seconds,
        "sampler_check": signatures[0],
        "second_model": names[1] if dual else "",
        "second_sampler_check": signatures[1] if dual else "",
    }


def checks(root, labels):
    """Collect the protocol checks saved during the original run. No policy calls."""
    logs = root / "logs"

    def entries(filename, pattern):
        return re.findall(pattern, (logs / (filename + ".log")).read_text(), re.M)

    sensors = entries("sensors", r"^pixel-identical, random stream isolated (\d+) (\w+)$")
    if sorted(int(x) for x, _ in sensors) != list(range(1, 51)):
        raise ValueError("Incomplete corruption check")
    cameras = [
        t
        for rank in range(4)
        for t in entries("checkc" + str(rank), r"^(\S+) (\w+) nominal (True|False) delta ([\d.]+)")
    ]
    if len({x[0] for x in cameras}) != 45 or sum(x[2] == "True" for x in cameras) != 40:
        raise ValueError("Incomplete camera check")
    pattern = r"^(\S+) (\d+) replans identical (\w+)$"
    pilot = entries("duplicate", pattern)
    if len(pilot) != 4 or pilot != entries("duplicate_graph", pattern):
        raise ValueError("Different duplicate checks")
    timing = entries("query_rgb", r"^timing (\S+) (\w+) (True|False) (\d+) ([\d.]+)$")
    groups = {key: {(uid, sub, n) for uid, sub, flag, n, _ in timing if key == flag} for key in ("True", "False")}
    if len(timing) != 18 or len(groups["True"]) != 9 or groups["False"] != groups["True"]:
        raise ValueError("Invalid timing controls")
    orientation = entries("axial_check", r"^axial (\S+) (\w+) (\w+) two queries verified$")
    if len(set(orientation)) != 8:
        raise ValueError("Incomplete camera factorization")
    blocks = {}
    for name in labels:
        content = (logs / ("check_" + name + ".log")).read_text()
        record, reuse = match(content, r"^(\{.*\}) reused (\d+)$")
        blocks[name] = {**ast.literal_eval(record), "reuse": int(reuse)}
    return {
        "sensor_pixel_matches": len(sensors),
        "nominal_camera_checks": 40,
        "additional_sensor_cases": 5,
        "replanning_after_first_chunk": len(cameras),
        "duplicate_and_graph": {x: {"replans": int(n), "sha256": h} for x, n, h in pilot},
        "query_rgb_replays_per_mode": len(timing) // 2,
        "query_rgb_replans_per_mode": sum(int(n) for _, _, n in groups["True"]),
        "geometry_queries": len(orientation) * 2,
        "verified_blocks_including_reuse": blocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--verified", nargs="+", help="Names of completed collect blocks to include in checks.json")
    args = parser.parse_args()
    pins = json.loads((args.docs / "weights.json").read_text())
    runs = []
    signatures = {}
    for path in sorted((args.root / "logs").glob("*.log")):
        result = job(path, pins)
        if result is None:
            continue
        for prefix in ("", "second_"):
            signature = result[prefix + "sampler_check"]
            if signature and signature != signatures.setdefault(result[prefix + "model"], signature):
                raise ValueError("Inconsistent sampler check")
        runs.append(result)
    write_csv(args.docs / "cost.csv", runs)
    if args.verified:
        (args.docs / "checks.json").write_text(json.dumps(checks(args.root, args.verified), indent=2) + "\n")
    print({k: sum(float(x[k] or 0) for x in runs) for k in ("episodes", "queries", "steps_including_replay", "wall_s")})


if __name__ == "__main__":
    main()
