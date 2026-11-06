"""Compare generated episodes against the demonstrations they were retargeted from.

The generated labels are what the OSC controller *commanded* while tracking a reference
derived from a demonstration, from a perturbed start. That is a valid action for the state, but
it is tracking data, not demonstration data: measured on two tasks, the per-step command change
(`|da|`, a jerk proxy) is 22-27% higher and `|a|` is 10-25% higher than the recordings. Twenty
five percent of every batch then teaches a different motion style, which is one candidate
explanation for a physical-state arm landing at zero.

This tool is the gate that has to pass *before* another training arm: it prints, per task, the
distributions that would have to match, and a verdict. It reads the cache and the LeRobot
parquet files, needs no simulator and no GPU.

    python tools/check_cache_fidelity.py --cache <dir> --data-root <libero root>
    python tools/check_cache_fidelity.py --cache <dir> --data-root ... --jerk-tolerance 0.15
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from ride_vla.data.episode_cache import read_episode  # noqa: E402

STATE_DIM = 8
ACTION_DIM = 7


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", required=True, help="episode cache directory")
    parser.add_argument("--data-root", required=True,
                        help="root holding <suite>_no_noops_1.0.0_lerobot directories")
    parser.add_argument("--jerk-tolerance", type=float, default=0.20,
                        help="allowed relative gap in mean |da| (default 0.20 = 20%%)")
    parser.add_argument("--magnitude-tolerance", type=float, default=0.20,
                        help="allowed relative gap in mean |a| per action dim")
    parser.add_argument("--limit", type=int, default=0, help="episodes per task to read")
    parser.add_argument("--json", default=None, help="write the numbers here as JSON")
    return parser.parse_args(argv)


def _suite_dirs(data_root: Path) -> list[Path]:
    return sorted(path for path in data_root.glob("*_no_noops_1.0.0_lerobot") if path.is_dir())


def task_index_map(suite_dir: Path) -> dict[str, int]:
    """Task text -> task_index, from the LeRobot metadata."""
    path = suite_dir / "meta" / "tasks.jsonl"
    mapping: dict[str, int] = {}
    if not path.exists():
        return mapping
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        mapping[str(entry.get("task", "")).strip()] = int(entry.get("task_index", -1))
    return mapping


def recorded_actions(suite_dir: Path, task: str, max_episodes: int = 40):
    """Raw (unnormalized) actions and states for one task, from the parquet files."""
    import pyarrow.parquet as pq

    index = task_index_map(suite_dir).get(task.strip())
    if index is None:
        return None, None, 0
    actions, states, episodes = [], [], 0
    for path in sorted(glob.glob(str(suite_dir / "data" / "chunk-*" / "*.parquet"))):
        table = pq.read_table(path, columns=["action", "observation.state", "task_index"])
        data = table.to_pydict()
        if not data["action"] or data["task_index"][0] != index:
            continue
        actions.append(np.asarray(data["action"], dtype=np.float64))
        states.append(np.asarray(data["observation.state"], dtype=np.float64))
        episodes += 1
        if episodes >= max_episodes:
            break
    if not actions:
        return None, None, 0
    return np.concatenate(actions), np.concatenate(states), episodes


def describe(actions: np.ndarray) -> dict:
    """Statistics over the six pose dimensions; the gripper is reported separately.

    The two spaces disagree on the gripper on purpose -- the cache stores the simulator command
    (+1 close / -1 open) and the dataset stores {0, 1} -- so including dim 6 in a magnitude
    comparison reports a 100% gap that is purely a unit difference (measured: it inflated the
    |a| gap from +8% to +20%).
    """
    if actions is None or len(actions) < 3:
        return {}
    pose = actions[:, :ACTION_DIM - 1]
    step = np.abs(np.diff(pose, axis=0)).mean()
    magnitudes = np.abs(pose).mean(axis=0)
    gripper = actions[:, -1]
    return {
        "steps": int(len(actions)),
        "jerk": float(step),
        "magnitudes": magnitudes.round(4).tolist(),
        "gripper_open_fraction": float((gripper < 0).mean() if gripper.min() < 0
                                       else (gripper > 0.5).mean()),
        "gripper_saturated_fraction": float((np.abs(gripper) > 0.99).mean()),
    }


def episodes_by_task(cache: Path, limit: int) -> dict[tuple[str, str], list[Path]]:
    """Group by the task stored *inside* the episode.

    The filename truncates the task at 60 characters (`write_episode`), which is enough to look
    the episode up but not enough to match `meta/tasks.jsonl`; three of seven tasks in the
    first cache went unmatched that way.
    """
    out: dict[tuple[str, str], list[Path]] = {}
    for path in sorted(Path(cache).rglob("*.npz")):
        episode = read_episode(path)
        out.setdefault((episode.suite, episode.task), []).append(path)
    if limit:
        out = {key: paths[:limit] for key, paths in out.items()}
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    cache = Path(args.cache)
    data_root = Path(args.data_root)
    suites = {path.name.split("_no_noops")[0]: path for path in _suite_dirs(data_root)}
    if not suites:
        raise SystemExit(f"no *_no_noops_1.0.0_lerobot directories under {data_root}")
    grouped = episodes_by_task(cache, args.limit)
    if not grouped:
        raise SystemExit(f"no episodes under {cache}")

    rows = []
    failures = 0
    print(f"{'suite':14s}{'task':40s}{'ep':>3s}{'jerk gen/ref':>16s}{'gap':>8s}"
          f"{'|a| gap':>9s}{'verdict':>9s}")
    for (suite, task), paths in sorted(grouped.items()):
        suite_dir = suites.get(suite)
        if suite_dir is None:
            print(f"{suite:14s}{task[:38]:40s}{len(paths):3d}   (no LeRobot dir for {suite})")
            continue
        reference, _states, ref_episodes = recorded_actions(suite_dir, task)
        generated = np.concatenate([read_episode(path).actions for path in paths])
        ref = describe(reference)
        gen = describe(generated)
        if not ref:
            print(f"{suite:14s}{task[:38]:40s}{len(paths):3d}   (task not found in the dataset)")
            continue
        jerk_gap = gen["jerk"] / ref["jerk"] - 1.0
        magnitude_gap = float(np.mean(np.abs(np.asarray(gen["magnitudes"])
                                             / np.maximum(np.asarray(ref["magnitudes"]), 1e-9))
                                      - 1.0))
        ok = abs(jerk_gap) <= args.jerk_tolerance and abs(magnitude_gap) <= args.magnitude_tolerance
        failures += 0 if ok else 1
        rows.append({"suite": suite, "task": task, "episodes": len(paths),
                     "reference_episodes": ref_episodes,
                     "generated": gen, "reference": ref,
                     "jerk_gap": jerk_gap, "magnitude_gap": magnitude_gap, "ok": ok})
        print(f"{suite:14s}{task[:38]:40s}{len(paths):3d}"
              f"{gen['jerk']:.4f}/{ref['jerk']:.4f}{jerk_gap:+8.1%}"
              f"{magnitude_gap:+9.1%}{'ok' if ok else 'OFF':>9s}")

    if rows:
        jerk = float(np.mean([row["jerk_gap"] for row in rows]))
        magnitude = float(np.mean([row["magnitude_gap"] for row in rows]))
        print(f"\nmean gap over {len(rows)} task(s): jerk {jerk:+.1%}, |a| {magnitude:+.1%} "
              f"(tolerance {args.jerk_tolerance:.0%} / {args.magnitude_tolerance:.0%})")
        print(f"{failures} of {len(rows)} task(s) outside tolerance")
        print("\nThe generated labels are what the controller commanded while tracking a\n"
              "retargeted reference, so a positive jerk gap is expected in kind; the question is\n"
              "whether it is small enough to mix 25% of them into every batch.")
        if args.json:
            Path(args.json).write_text(json.dumps({"rows": rows, "mean_jerk_gap": jerk,
                                                   "mean_magnitude_gap": magnitude}, indent=2))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
