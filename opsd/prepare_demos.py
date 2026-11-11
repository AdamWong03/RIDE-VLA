"""Stage 0 inputs: the few-shot demonstrations, their norm stats, and a reference store.

    python -m opsd.prepare_demos --out RUN --per-task 1 --seed 0

Writes

* ``RUN/demo_episodes.json``  which LeRobot episodes every arm trains on (fixed once);
* ``RUN/assets/physical-intelligence/libero/norm_stats.json``  q01/q99 of *those* episodes.
  A few-shot setting should not borrow statistics from the full dataset. Every checkpoint of
  the run carries these, and rollouts are tagged with their digest;
* ``RUN/demos/<key>/``  the demonstrations in the episode-store format (224 frames, robot
  state, env step), so actors can use them as references without LeRobot.

``--per-task 1`` on ``physical-intelligence/libero`` gives 40 trajectories (one per task of
the four suites), the few-shot budget piRL uses for pi0.5 (arXiv 2510.25889, Table 3).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from opsd.data import _episode_tasks, select_demo_episodes
from opsd.inputs import ASSET_ID, compute_norm_stats, norm_stats_digest, save_norm_stats
from opsd.store import Episode, write_episode


def _uint8_hwc(frame) -> np.ndarray:
    from openpi.policies.libero_policy import _parse_image  # noqa: PLC2701 - the exact conversion openpi trains with
    from openpi_client import image_tools

    image = _parse_image(np.asarray(frame))
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(image, 224, 224))


def main(argv=None) -> int:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="physical-intelligence/libero")
    p.add_argument("--out", required=True)
    p.add_argument("--per-task", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--selection", default=None, help="reuse an existing demo_episodes.json instead of drawing")
    p.add_argument("--no-store", action="store_true", help="skip exporting the reference store")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.selection:
        selection = json.loads(Path(args.selection).read_text())["episodes"]
    else:
        selection = select_demo_episodes(args.repo, args.per_task, args.seed)
    episodes = sorted(e for eps in selection.values() for e in eps)

    meta = LeRobotDatasetMetadata(args.repo)
    tasks_of = _episode_tasks(meta)
    dataset = LeRobotDataset(args.repo, episodes=episodes)
    columns = dataset.hf_dataset.with_format("numpy")
    states = np.stack(columns["state"]).astype(np.float64)
    actions = np.stack(columns["actions"]).astype(np.float64)
    stats = compute_norm_stats(states, actions)
    stats_path = save_norm_stats(out / "assets" / ASSET_ID, stats)
    digest = norm_stats_digest(stats)
    (out / "demo_episodes.json").write_text(json.dumps({
        "repo": args.repo, "per_task": args.per_task, "seed": args.seed, "num_episodes": len(episodes),
        "num_frames": int(len(states)), "norm_digest": digest, "episodes": selection}, indent=1))
    print(f"{len(episodes)} episodes, {len(states)} frames, norm stats -> {stats_path} ({digest})")

    if args.no_store:
        return 0
    # Rows grouped by episode in load order (see DemoDataset on LeRobot's subset indexing).
    row_episode = np.asarray(columns["episode_index"]).reshape(-1)
    for episode in episodes:
        rows = np.flatnonzero(row_episode == episode)
        if len(rows) == 0 or np.any(np.diff(rows) != 1):
            raise ValueError(f"episode {episode}: rows missing or not contiguous")
        frames = [dataset[int(i)] for i in rows]
        arrays = {
            "base": np.stack([_uint8_hwc(f["image"]) for f in frames]),
            "wrist": np.stack([_uint8_hwc(f["wrist_image"]) for f in frames]),
            "state": np.stack([np.asarray(f["state"]) for f in frames]).astype(np.float32),
            "actions": np.stack([np.asarray(f["actions"]) for f in frames]).astype(np.float32),
            "step": np.arange(len(frames), dtype=np.int32),
        }
        write_episode(out / "demos", Episode(meta={
            "key": f"demo_{episode:05d}", "source": "demo", "episode_index": int(episode),
            "prompt": tasks_of[int(episode)], "success": True, "num_frames": len(frames), "group": None,
            "norm_digest": digest}, arrays=arrays))
    print(f"reference store -> {out / 'demos'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
