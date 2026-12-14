"""Compare the numeric, video and render clocks without generating any training examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ecsd.data.cache import decode_frame
from ecsd.data.index import select_motion_frames
from ecsd.eval.privileged.manifest import write_csv

CAMERAS = (
    ("agentview_image", "agentview_rgb", "observation.images.image"),
    ("robot0_eye_in_hand_image", "eye_in_hand_rgb", "observation.images.wrist_image"),
)
OFFSETS = (-2, -1, 0, 1, 2)


def scores(cache, source, indices):
    """Offset k means cache[t+k] vs source[t]. Never wrap a boundary."""
    t = np.asarray(indices)
    if cache.shape != source.shape or not t.size or t.min() < 2 or t.max() + 2 >= len(source):
        raise ValueError("Invalid comparison window")
    ref = source[t].astype(np.float32)
    values = {k: np.mean(np.abs(cache[t + k].astype(np.float32) - ref), dtype=float) for k in OFFSETS}
    return {
        "n": len(t),
        "min_offset": min(values, key=values.get),
        **{"mae_" + str(k): round(v, 5) for k, v in values.items()},
    }


def video(directory, key, episode):
    import av

    (path,) = (directory / "videos").glob(f"*/{key}/episode_{episode:06d}.mp4")
    with av.open(str(path)) as f:
        f.streams.video[0].thread_count = 1
        # Undo the LeRobot rotation to match native simulator coordinates.
        return np.stack([frame.to_ndarray(format="rgb24")[::-1, ::-1] for frame in f.decode(video=0)])


def rgb(cache, episode, sample, directory):
    import cv2

    cv2.setNumThreads(1)

    def resize(frame):
        return cv2.resize(np.ascontiguousarray(frame), (128, 128), interpolation=cv2.INTER_AREA)

    for name, key, column in CAMERAS:
        prefix = "img_" + name
        blob, offsets = cache[prefix + "blob"], cache[prefix + "offsets"]
        rendered = np.stack([resize(np.asarray(decode_frame(blob, offsets, j))) for j in range(len(offsets) - 1)])
        t, _ = select_motion_frames(rendered, 16, (-2, 2))
        sources = {"hdf5": sample["obs"][key][()], "lerobot": video(directory, column, episode)}
        for label, frames in sources.items():
            if frames.shape != rendered.shape:
                frames = np.stack([resize(x) for x in frames])
            for region, subset in (("interior", range(2, len(rendered) - 2)), ("motion", t)):
                yield {"camera": name, "source": label, "subset": region, **scores(rendered, frames, subset)}


def inspect(record, path, suite, data):
    import h5py

    omitted = {line.partition(":")[0] for line in record["unmatched_demos"]}
    directory = data / (suite + "_no_noops_1.0.0_lerobot")
    episode = int(path.stem.split("__")[-1])
    hdf = data / "hdf5" / (suite + "_no_noops") / Path(record["hdf5"]).name
    with h5py.File(hdf, "r") as f, np.load(path, allow_pickle=False) as cache:
        actions = cache["actions"]
        deltas, err, present = [], [], []
        demos = f["data"]
        if not omitted <= set(demos) or len(demos) - len(omitted) != record["episodes_kept"]:
            raise ValueError("Unexpected demonstration inventory")
        for key in sorted(set(demos) - omitted):
            sample = demos[key]
            joints = np.concatenate([sample["obs"][k][:-1] for k in ("joint_states", "gripper_states")], axis=1)
            states = sample["states"][:, 1:10]
            deltas.append(np.max(np.abs(joints - states[:-1]), axis=1))
            err.append(np.max(np.abs(joints - states[1:]), axis=1))
            if sample["actions"].shape == actions.shape:
                present.append((np.max(np.abs(actions - sample["actions"][()])), key))
        matches = [(e, k) for e, k in present if e < 1e-6]
        if len(matches) != 1:
            raise ValueError(("Non-unique match by controls", path, present))
        max_diff, key = matches[0]
        err, deltas = np.concatenate(err), np.concatenate(deltas)
        info = {"suite": suite, "task": record["task"], "episode": episode, "demo": key}
        timing = {
            **info,
            "demos": len(demos) - len(omitted),
            "transitions": len(err),
            "joint_max_t": f"{deltas.max():.9g}",
            "joint_max_next": f"{err.max():.9g}",
            "next_more_precise": int((err < deltas).sum()),
            "actions_compared": len(actions),
            "max_action_error": f"{max_diff:.9g}",
        }
        rows = [{**info, **r} for r in rgb(cache, episode, demos[key], directory)]
    return timing, rows


def reversals(commands, aperture):
    """Finger travel on intervals [t+k,t+k+1], signed in the new commanded direction, in mm."""
    g, width = np.sign(commands), np.asarray(aperture, dtype=float)
    if g.shape != width.shape or not np.isin(g, [-1, 1]).all():
        raise ValueError("Invalid gripper observations")
    for t in np.flatnonzero(np.diff(g)) + 1:
        if t >= 4 and t + 5 < len(g) and np.all(g[t - 4 : t] == g[t - 1]) and np.all(g[t : t + 5] == g[t]):
            yield "close" if g[t] > 0 else "open", -1000 * g[t] * np.diff(width[t - 4 : t + 6])


def events(data):
    import h5py

    samples = {"open": [], "close": []}
    for manifest in sorted((data / "pairs_v2").glob("*/manifest.json")):
        suite = manifest.parent.name.removesuffix("_pairs_v2")
        for task in json.loads(manifest.read_text())["tasks"].values():
            omitted = {line.partition(":")[0] for line in task["unmatched_demos"]}
            source = data / "hdf5" / (suite + "_no_noops") / Path(task["hdf5"]).name
            with h5py.File(source, "r") as f:
                keys = sorted(set(f["data"]) - omitted)
                if len(keys) != task["episodes_kept"]:
                    raise ValueError("Changed demonstrations")
                for key in keys:
                    demo = f["data"][key]
                    finger = demo["states"][:, 8:10]
                    width = np.abs(finger[:, 0] - finger[:, 1])
                    for sign, travel in reversals(demo["actions"][:, 6], width):
                        samples[sign].append(travel)
    return [
        {
            "command": sign,
            "interval_start": k,
            "n": len(values),
            "median_mm": round(np.median(values), 6),
            "mean_mm": round(np.mean(values), 6),
            "positive": int((values > 0).sum()),
        }
        for sign, records in samples.items()
        for k, values in zip(range(-4, 5), np.stack(records).T, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--events", action="store_true", help="Only check sign changes against physical motion")
    args = parser.parse_args()
    if args.events:
        write_csv(args.out / "gripper_clock.csv", events(args.data))
        return
    numeric, pixels = [], []
    for manifest in sorted((args.data / "pairs_v2").glob("*/manifest.json")):
        suite = manifest.parent.name.removesuffix("_pairs_v2")
        paths = {p.name: p for p in manifest.parent.glob("part*/*.npz")}
        for task in json.loads(manifest.read_text())["tasks"].values():
            clock, samples = inspect(task, paths[task["files"][0]], suite, args.data)
            numeric.append(clock)
            pixels.extend(samples)
            print(
                len(numeric),
                suite,
                clock["demo"],
                clock["joint_max_next"],
                [r["min_offset"] for r in samples if r["subset"] == "motion"],
                flush=True,
            )
    if len(numeric) != 40:
        raise ValueError("Incomplete clock audit")
    write_csv(args.out / "joint_clock.csv", numeric)
    write_csv(args.out / "pixel_clock.csv", pixels)


if __name__ == "__main__":
    main()
