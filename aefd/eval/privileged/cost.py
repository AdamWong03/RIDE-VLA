"""Account for actual jobs and restarts, counting only completed episode units in each invocation."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

from aefd.eval.privileged.manifest import write_csv
from aefd.eval.privileged.rollout import CHANNELS, COUPLED, TRANSFER
from aefd.eval.privileged.stats import load_csv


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
    if not interrupted and len(episodes) != missing:
        # Earlier workers printed fields separately. Recover only intact model-through-step spans.
        records = re.findall(rf" {model} (\w+) (\w+-\d+) (None|\d+) (\d+)", text)
        if (
            len(records) != missing
            or text.count("episode ") != missing
            or len({(v, uid, j) for v, uid, j, _ in records}) != missing
            or any(v not in views for v, *_ in records)
            or "retry render " in text
        ):
            raise ValueError(f"Check episode accounting in {path}")
        episodes = [(v, j, n) for v, _, j, n in records]
        if len(episodes) == 0:
            raise ValueError(f"Unexpected episode lines in {path}")
        print("interleaved output", path.name, len(episodes))
        recovered = True
    else:
        recovered = False
    dual = views[0] in TRANSFER
    saved_queries = sum(
        ((int(steps) + 4) // 5 - (0 if branch == "None" else int(branch)))
        * (3 if dual else 2 if view in CHANNELS or view in COUPLED else 1)
        + 4 * int(view in COUPLED)
        for view, branch, steps in episodes
    )
    if interrupted:
        status = path.with_suffix(".exit")
        terminated = status.is_file() and status.read_text().strip() == "143"
        if len(episodes) > missing or re.search(r"^complete ", text, re.M) or not (terminated or "Traceback" in text):
            raise ValueError(f"Not an interrupted worker log: {path}")
        seconds, queries = None, saved_queries
    else:
        if views[0] in COUPLED and text.count("paired velocity masks verified 8") != 1:
            raise ValueError("Unverified paired sampler")
        completed, seconds = match(text, r"^complete (\d+) wall_seconds ([\d.]+)")
        queries = int(match(text, r"^served (\d+) queries"))
        if (
            total != int(completed)
            or missing != len(episodes)
            or queries < saved_queries
            or (recovered and queries != saved_queries)
        ):
            raise ValueError(f"Check episode accounting in {path}")
    loaded = re.findall(r"^loading (\w+) (\w+)$", text, re.M)
    names = [model, "fm20"] if dual else [model]
    if loaded != [(name, pins[name]["sha256"]) for name in names]:
        raise ValueError("Wrong weights")
    times = re.findall(r"^ready (\w+) ([\d.]+) s", text, re.M)
    signatures = re.findall(r"^order and padding checks (\w+)$", text, re.M)
    if [x[0] for x in times] != names or len(signatures) != len(names):
        raise ValueError("Missing sampler checks")
    renders = {}
    for camera in ("wrist", "front"):
        pattern = rf"^matched {camera} \S+ \d+ (\d+) (\d+) (\d+) [0-9a-f]{{64}} [0-9a-f]{{64}}$"
        frames = re.findall(pattern, text, re.M)
        if len(frames) != text.count(f"matched {camera} "):
            raise ValueError(f"Incomplete {camera} record")
        renders[camera + "_matches"] = len(frames)
        renders[camera + "_extra_renders"] = sum(int(r[0]) for r in frames)
        renders[camera + "_max_changed_channels"] = max((int(r[1]) for r in frames), default=0)
        renders[camera + "_max_abs"] = max((int(r[2]) for r in frames), default=0)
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
        **renders,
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


def probe_cost(root, docs):
    """Count only measured sections of additional frozen probes, excluding rollout queries and padding."""
    logs = root / "logs"

    def record(name, model, states, per_state, elapsed):
        return {
            "job": name,
            "model": model,
            "states": states,
            "sampled_chunks": states * per_state,
            "measured_s": round(elapsed, 2),
        }

    def last(text, pattern):
        records = re.findall(pattern, text, re.M)
        if not records:
            raise ValueError(f"Missing completed probe: {pattern}")
        n, seconds = records[-1]
        return int(n), float(seconds)

    states = len(load_csv(docs / "branches.csv"))
    for model in ("fm30", "released", "fm20", "sd20", "sd30"):
        count = 0
        for name in (["fields_sample"] if model == "fm30" else []) + ["field_" + model]:
            log = (logs / (name + ".log")).read_text()
            draws = int(match(log, rf"^device \d+ {model} (\d+)$"))
            load = float(match(log, rf"^ready {model} ([\d.]+) s$"))
            n, seconds = last(log, r"^(\d+) branches ([\d.]+) s$")
            count += n
            yield record(name, model, n, 2 * (1 + draws), load + seconds)
        if count != states:
            raise ValueError(f"Incomplete field count for {model}")

    log = (logs / "progression.log").read_text()
    n, elapsed = last(log, r"^landmarks (\d+) ([\d.]+)$")
    yield record("progression_replay", "", n, 0, elapsed)
    for model in ("fm30", "sd30"):
        end = float(match(log, rf"^done {model} ([\d.]+)$"))
        # Four extra queries per FM30 landmark check the non-contiguous storage control.
        yield record("progression", model, n, 22 if model == "fm30" else 18, end - elapsed)
        elapsed = end

    log = (logs / "descriptors.log").read_text()
    for model in ("fm20", "fm30"):
        n, seconds = last(log, rf"^{model} (\d+) matched ([\d.]+) s$")
        if n != states:
            raise ValueError("Incomplete descriptor count")
        yield record("descriptors", model, n, 3 * 2 * 8, seconds)

    from aefd.eval.privileged.coupling import MASKS, MODELS, N

    for model in MODELS:
        log = (logs / f"coupling_{model}.log").read_text()
        n, seconds = last(log, rf"^{model} (\d+) verified ([\d.]+) s$")
        if n != states:
            raise ValueError("Incomplete velocity coupling count")
        yield record("coupling", model, n, len(MASKS) * (1 + N), seconds)

    for split in ("primary", "reserve"):
        text = (logs / ("touch_" + split + ".log")).read_text()
        n, seconds = last(text, r"^complete (\d+) ([\d.]+) s$")
        data = load_csv(docs / ("touch_" + split + ".csv"))
        if len(data) != n:
            raise ValueError("Incomplete contact count")
        queries = sum(1 + (int(row["step"]) > 0) for row in data if row["step"])
        yield record("touch_" + split, "fm30", queries, 2 * 9, seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--verified", nargs="+", help="Names of completed collect blocks to include in checks.json")
    parser.add_argument("--probes", action="store_true", help="Account for the additional completed VLA probes")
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
    if args.probes:
        probes = list(probe_cost(args.root, args.docs))
        write_csv(args.docs / "probe_cost.csv", probes)
        print("probes", {k: sum(x[k] for x in probes) for k in ("sampled_chunks", "measured_s")})
    print({k: sum(float(x[k] or 0) for x in runs) for k in ("episodes", "queries", "steps_including_replay", "wall_s")})


if __name__ == "__main__":
    main()
