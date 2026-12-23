"""Strictly paired LIBERO counts and the pre-registered seed-42 decision."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aefd.calibration import load_calibration
from aefd.data.index import SUITES
from aefd.eval import libero_env
from aefd.eval.libero_plus import INSTANCES, STANDARD_INSTANCES, TRACKS, TRIALS, plan
from aefd.eval.matrix import EXPORTS, evaluation_root
from aefd.experiment import DEFAULT_MACHINE, Machine, check_checkpoint, write_json
from aefd.recipe import INPUT_CONTRACT, SEEDS, Arm

BENCHMARKS = {"libero_plus": INSTANCES, "libero": STANDARD_INSTANCES}
CONTRASTS = (("G2", "G1"), ("G2", "G3"), ("G3", "G1"), ("G2", "G0"), ("G1", "G0"), ("G3", "G0"))
DRAWS = 20_000


def read_counts(root: Path, bench: str) -> dict:
    """Reject partial, overlapping or additional blocks, even if the totals happen to match."""
    units = plan(list(SUITES), unit=10, counts=BENCHMARKS[bench])
    paths = {p.stem: p for p in (root / "results").glob("*.json")}
    if set(paths) != {u.name for u in units}:
        raise ValueError(f"{root}: expected exactly {len(units)} result blocks, found {len(paths)}")
    result = {}
    for unit in units:
        payload = json.loads(paths[unit.name].read_text())
        if (payload["suite"], payload["start"], payload["count"]) != (unit.suite, unit.start, unit.count):
            raise ValueError(f"wrong block identity {unit.name}")
        count = 0
        for category, counts in payload["categories"].items():
            n, ok = counts["total_count"], counts["success_count"]
            if (
                category not in (TRACKS if bench == "libero_plus" else (unit.suite,))
                or type(n) is not int
                or type(ok) is not int
                or n <= 0
                or not 0 <= ok <= n
            ):
                raise ValueError(f"invalid category counts {unit.name} {category}")
            count += n
            result[unit.suite, unit.start, category] = n, ok
        if count != unit.count:
            raise ValueError(f"incomplete counts in {unit.name}")
    return result


def paired_rows(machine, seed, export, bench, arms, identity, calibration):
    columns = {}
    baseline = None
    denominators = None
    teacher = None
    for group in ["G0", *arms]:
        root = evaluation_root(machine, group, seed, export) / bench
        protocol = json.loads((root / "protocol.json").read_text())
        checkpoint = machine.init if group == "G0" else machine.run(group, seed) / export
        if Path(protocol.pop("checkpoint")) != checkpoint.resolve():
            raise ValueError(f"{root}: unexpected evaluation checkpoint")
        meta = check_checkpoint(checkpoint)
        digest = identity["init_sha256"]
        if group != "G0":
            expected = (group, seed, group.updates, export, identity, calibration if group.distilled else None)
            actual = tuple(meta[k] for k in ("arm", "seed", "updates", "checkpoint", "identity", "calibration"))
            if actual != expected:
                raise ValueError(f"{checkpoint}: training protocol mismatch")
            digest = meta["weights_sha256"]
            if group.distilled:
                if not meta["teacher_sha256"] or (teacher and meta["teacher_sha256"] != teacher):
                    raise ValueError(f"{checkpoint}: different initial teachers")
                teacher = meta["teacher_sha256"]
        if protocol.pop("weights_sha256") != digest:
            raise ValueError(f"{root}: scores belong to a different checkpoint")
        if baseline is None:
            baseline = protocol
            expected_protocol = {
                "bench": bench,
                "norm_sha256": identity["norm_sha256"],
                "input_contract": INPUT_CONTRACT,
                "max_steps": libero_env.STEP_BUDGET,
                "stack": libero_env.FROZEN_STACK,
                "unit": 10,
                "trials": TRIALS if bench == "libero" else 1,
                "replan_steps": 5,
                "flow_steps": 10,
                "env_seed": libero_env.SEED,
                "settle_steps": libero_env.NUM_STEPS_WAIT,
                "image_size": libero_env.RESIZE,
                "suites": sorted(SUITES),
                "max_tasks": 0,
                "only_tracks": None,
                "per_track": None,
            }
            if any(protocol[key] != value for key, value in expected_protocol.items()):
                raise ValueError(f"{root}: unexpected evaluation protocol")
        if protocol != baseline:
            raise ValueError(f"{root}: evaluation settings differ from G0")
        counts = read_counts(root, bench)
        current = {k: n for k, (n, _) in counts.items()}
        if denominators is not None and current != denominators:
            raise ValueError(f"{root}: unpaired category counts")
        denominators = current
        columns[group] = counts
    for key, n in denominators.items():
        suite, start, category = key
        yield {
            "benchmark": bench,
            "suite": suite,
            "start": start,
            "category": category,
            "total": n,
            **{str(group): counts[key][1] for group, counts in columns.items()},
        }


def bootstrap(counts: np.ndarray, groups: list[str], contrasts=CONTRASTS) -> dict:
    """Counts are [block, total and successes]. Resample whole paired blocks, then divide totals."""
    totals = counts.sum(axis=0)
    rates = 100 * totals[1:] / totals[0]
    rng = np.random.default_rng(42)
    simulated = np.empty((DRAWS, len(groups)))
    for start in range(0, DRAWS, 250):
        index = rng.integers(len(counts), size=(min(250, DRAWS - start), len(counts)))
        draw = counts[index].sum(axis=1)
        simulated[start : start + len(draw)] = 100 * draw[:, 1:] / draw[:, :1]
    scores = {
        g: {"successes": int(n), "percent": float(rate)} for g, n, rate in zip(groups, totals[1:], rates, strict=True)
    }
    differences = {}
    for a, b in contrasts:
        i, j = groups.index(a), groups.index(b)
        ci = np.percentile(simulated[:, i] - simulated[:, j], [2.5, 97.5])
        delta = int(totals[i + 1] - totals[j + 1])
        differences[f"{a}-{b}"] = {"successes": delta, "pp": 100 * delta / int(totals[0]), "ci95": ci.tolist()}
    return {"total": int(totals[0]), "scores": scores, "contrasts": differences}


def summarize(rows, groups):
    contrasts = CONTRASTS + ((("G2", "G1b"),) if "G1b" in groups else ())
    blocks = defaultdict(lambda: np.zeros(len(groups) + 1, dtype=np.int64))
    tracks = defaultdict(list)
    buckets = defaultdict(lambda: defaultdict(lambda: np.zeros(len(groups) + 1, dtype=np.int64)))
    for row in rows:
        counts = [row["total"], *(row[group] for group in groups)]
        blocks[row["suite"], row["start"]] += counts
        category = row["category"]
        tracks[category].append(counts)
        if category in TRACKS:
            name = "camera_sensor" if category in ("Camera Viewpoints", "Sensor Noise") else "other_five"
            buckets[name][row["suite"], row["start"]] += counts
    result = bootstrap(np.stack(list(blocks.values())), groups, contrasts)
    result["categories"] = {k: bootstrap(np.asarray(v), groups, contrasts) for k, v in tracks.items()}
    if buckets:
        result["subsets"] = {
            name: bootstrap(np.stack(list(values.values())), groups, contrasts) for name, values in buckets.items()
        }
    return result


def gate(ema: dict) -> dict:
    plus = ema["libero_plus"]["contrasts"]
    gain = plus["G2-G1"]
    checks = {
        "plus_target": gain["pp"] >= 1.0,
        "plus_ci_positive": gain["ci95"][0] > 0,
        "standard_improved": ema["libero"]["contrasts"]["G2-G1"]["pp"] > 0,
    }
    decision = "stop"
    if all(checks.values()):
        low, high = plus["G2-G3"]["ci95"]
        decision = "clean_view" if low > 0 else "same_view" if high < 0 else "unresolved"
    return {**checks, "passed": all(checks.values()), "decision": decision}


def aggregate_seeds(tables):
    """Cross training-seed resampling with a common draw of paired evaluation blocks."""
    blocks = []
    groups = ["G0", "G1", "G2", "G3"]
    for rows in tables:
        by_unit = defaultdict(lambda: np.zeros(len(groups) + 1, dtype=np.int64))
        for row in rows:
            by_unit[row["suite"], row["start"]] += [row["total"], *(row[g] for g in groups)]
        blocks.append(np.stack([by_unit[k] for k in sorted(by_unit)]))
    counts = np.stack(blocks)
    if not np.all(counts[:, :, 0] == counts[0, :, 0]):
        raise ValueError("seed panels have different evaluation blocks")
    totals = counts.sum(axis=1)
    rates = 100 * totals[:, 1:] / totals[:, :1]
    scores = {g: {"mean": float(x.mean()), "sd": float(x.std(ddof=1))} for g, x in zip(groups, rates.T, strict=True)}
    rng = np.random.default_rng(42)
    simulations = np.empty((DRAWS, len(groups)))
    for i in range(0, DRAWS, 100):
        size = min(100, DRAWS - i)
        seeds = rng.integers(len(counts), size=(size, len(counts), 1))
        units = rng.integers(counts.shape[1], size=(size, 1, counts.shape[1]))
        draw = counts[seeds, units].sum(axis=(1, 2))
        simulations[i : i + size] = 100 * draw[:, 1:] / draw[:, :1]
    contrasts = {}
    for a, b in CONTRASTS:
        i, j = groups.index(a), groups.index(b)
        contrasts[f"{a}-{b}"] = {
            "pp": float((rates[:, i] - rates[:, j]).mean()),
            "ci95": np.percentile(simulations[:, i] - simulations[:, j], [2.5, 97.5]).tolist(),
        }
    return {"scores": scores, "contrasts": contrasts}


def report(machine, stage2=False):
    identity = check_checkpoint(machine.run(Arm.FM, SEEDS[0]) / "final_ema")["identity"]
    calibration = load_calibration(machine.calibration, identity)
    folder = machine.output_root / "report"
    panels = defaultdict(list)
    for seed in SEEDS if stage2 else SEEDS[:1]:
        arms = [Arm.FM, Arm.DIRECT_VEL, Arm.SAME_VIEW]
        if stage2 and seed == SEEDS[0]:
            arms.append(Arm.LONG_FM)
        for export in EXPORTS:
            destination = folder / f"s{seed}" / export
            destination.mkdir(parents=True, exist_ok=True)
            summary, units = {}, []
            for bench in BENCHMARKS:
                rows = list(paired_rows(machine, seed, export, bench, arms, identity, calibration))
                summary[bench] = summarize(rows, ["G0", *arms])
                panels[export, bench].append(rows)
                units.extend(rows)
            with (destination / "units.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(units[0]))
                writer.writeheader()
                writer.writerows(units)
            write_json(destination / "summary.json", summary)
            if seed == SEEDS[0] and export == "final_ema":
                decision = gate(summary)
    # Publish the decision only when both complete Student and EMA panels have passed validation.
    write_json(folder / "gate.json", {**decision, "identity": identity, "weight": calibration["weight"]})
    print(json.dumps(decision, indent=2))
    if stage2:
        for export in EXPORTS:
            summary = {b: aggregate_seeds(panels[export, b]) for b in BENCHMARKS}
            write_json(folder / f"{export}_seeds.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--stage2", action="store_true", help="also require G1b and seeds 43 and 44")
    report_args = parser.parse_args()
    report(Machine.read(report_args.config), report_args.stage2)


if __name__ == "__main__":
    main()
