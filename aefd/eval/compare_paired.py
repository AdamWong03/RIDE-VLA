"""Compare paired_msd against paired_mse and paired_fm on the same valid initial states."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from aefd.arms import arm_spec
from aefd.eval.paired_libero import paired_outcome, read_results, record_uid, short_suite, summarize

_REQUIRED = {"paired_msd", "paired_mse", "paired_fm"}
_CONTROLS = ("dev_manifest_sha256", "train_manifest_sha256", "norm_stats_sha256", "paraphrase_file_sha256",
             "env_seed", "flow_steps", "replan_steps", "input_contract", "scene_setup", "physics_digest",
             "sensor_noise", "max_steps", "image_size", "settle_steps", "train_seed", "train_step", "weights",
             "paired_distance_mask", "init", "train_controls", "world_size", "ema_decay",
             "fast_sim", "graph_batches", "manifest_uids")


def _matched_runs(directories: Sequence[Path]):
    by_arm = defaultdict(dict)
    reference = schedule = None
    checkpoints = {}
    for directory in directories:
        protocol = json.loads((directory / "protocol.json").read_text())
        arm, seed = protocol["arm"], protocol["noise_seed"]
        if not arm_spec(arm).fixed_pairing or protocol["wrist_mask"] is not True:
            raise ValueError(f"{directory}: expected a wrist-masked paired arm")
        if seed in by_arm[arm]:
            raise ValueError(f"{directory}: duplicate run for {arm} noise seed {seed}")
        controls = {key: protocol[key] for key in _CONTROLS}
        if reference is None:
            reference = controls
        different = [k for k in controls if controls[k] != reference[k]]
        if different:
            raise ValueError(f"{directory}: different comparison controls {different}")
        if arm in ("paired_msd", "paired_mse"):
            if not protocol.get("sd_schedule") or (schedule is not None and schedule != protocol["sd_schedule"]):
                raise ValueError("D and E use different auxiliary schedules")
            schedule = protocol["sd_schedule"]
        ckpt = tuple(protocol[k] for k in ("checkpoint", "weights_bytes", "weights_mtime_ns"))
        if checkpoints.setdefault(arm, ckpt) != ckpt:
            raise ValueError(f"{arm}: repeat noise runs must use the same checkpoint")
        rows = read_results(directory / "results.jsonl")
        if rows.keys() - set(protocol["manifest_uids"]):
            raise ValueError(f"{directory}: results outside the development manifest")
        by_arm[arm][seed] = rows
    if missing := _REQUIRED.difference(by_arm):
        raise ValueError(f"missing comparison arms {sorted(missing)}")
    seeds = sorted(by_arm["paired_msd"])
    if any(sorted(runs) != seeds for runs in by_arm.values()):
        raise ValueError("all arms must use the same policy noise seeds")
    return by_arm, seeds, reference


def _deltas(treatment, control, uids, seeds):
    """Each cluster gets one paired difference after averaging its noise repetitions."""
    clusters = defaultdict(list)
    for uid in uids:
        first = treatment[seeds[0]][uid]
        key = f"{short_suite(first['suite'])}/{first['task']}", first["initial_physics_digest"]
        for seed in seeds:
            a = treatment[seed][uid]["outcome"] == "both_success"
            b = control[seed][uid]["outcome"] == "both_success"
            clusters[key].append(int(a) - int(b))
    by_task = defaultdict(list)
    for (task, _), differences in clusters.items():
        by_task[task].append(float(np.mean(differences)))
    values = [value for group in by_task.values() for value in group]
    return {
        "initial_states": len(values),
        "delta_psr": float(np.mean(values)),
        "cluster_se": float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None,
        "by_task": {task: {"initial_states": len(group), "delta_psr": float(np.mean(group))}
                    for task, group in by_task.items()},
    }


def compare(directories: Sequence[Path]) -> dict:
    """Exclude an initial state from every arm if any requested repetition is invalid or missing."""
    by_arm, seeds, controls = _matched_runs(directories)
    common, excluded = [], {}
    for uid in sorted(controls["manifest_uids"]):
        reasons, starts = [], set()
        for arm, runs in by_arm.items():
            for seed, rows in runs.items():
                row = rows.get(uid)
                if row is None or not row["valid"]:
                    reason = "missing" if row is None else row.get("reason") or "invalid"
                    reasons.append(f"{arm}/{seed}: {reason}")
                    continue
                if uid != record_uid(row):
                    raise ValueError(f"{arm}/{seed}: result identity differs from {uid}")
                clean, perturbed = row["success_clean"], row["success_perturbed"]
                if (not isinstance(clean, bool) or not isinstance(perturbed, bool)
                        or row["outcome"] != paired_outcome(clean, perturbed)):
                    raise ValueError(f"{arm}/{seed}: inconsistent paired outcome for {uid}")
                digest = row.get("initial_physics_digest")
                if not digest or digest != row.get("perturbed_initial_physics_digest"):
                    reasons.append(f"{arm}/{seed}: unverified initial physics")
                starts.add((row["suite"], row["task"], digest))
        if len(starts) > 1:
            reasons.append("initial physics or task differs between runs")
        if reasons:
            excluded[uid] = reasons
        else:
            common.append(uid)
    if not common:
        raise ValueError("no common valid initial states")
    return {
        "controls": controls, "noise_seeds": seeds, "valid_uids": common, "excluded": excluded,
        "arms": {arm: summarize([runs[seed][uid] for uid in common for seed in seeds])
                 for arm, runs in by_arm.items()},
        "contrasts": {label: _deltas(by_arm["paired_msd"], by_arm[other], common, seeds)
                      for label, other in (("E-D", "paired_mse"), ("E-C", "paired_fm"))},
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="paired evaluation directories, one per arm and noise seed")
    parser.add_argument("--out", required=True, type=Path, help="comparison JSON file")
    args = parser.parse_args(argv)
    report = compare(args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Compared {len(report['valid_uids'])} initial states, excluded {len(report['excluded'])}")


if __name__ == "__main__":
    main()
