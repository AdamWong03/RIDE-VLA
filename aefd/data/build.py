"""Render one task at a time. A manifest is published only after all requested shards pass audit."""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

from aefd.data.cache import FORMAT, QUALITY, ROW, FrameWriter, Shard, encode, sha256
from aefd.data.index import Demo, Task, match_demos, read_episodes, tasks
from aefd.data.pairs import VARIANTS, sample_variant
from aefd.data.scene import CAMERAS, SIDE, open_scene
from aefd.eval.libero_env import environment
from aefd.experiment import DEFAULT_MACHINE, Machine, write_json


def _render(task, demo, source, scene, seed, rows, writer):
    xml = source.attrs["model_file"]
    scene.restore(xml)
    key = (seed, zlib.crc32(task.key.encode()), demo.episode)
    rng = np.random.default_rng(key)
    variants = [sample_variant(rng, task.prompt, scene.camera_args) for _ in range(VARIANTS)]
    states = source["states"][:]
    if not np.isfinite(states).all():
        raise ValueError(f"{task.key}/{demo.name}: non-finite simulation state")
    samples = {}
    for frame, state in enumerate(states):
        clean = scene.clean(state)
        noise = np.random.default_rng((*key, frame + 1))
        slots = [clean, *(v.apply(scene.variant(clean, v.scene), noise) for v in variants)]
        writer.write(slots, rows[frame]["images"])
        if frame in (0, len(states) // 2, len(states) - 1):
            scene.check_replay(state, clean)
            samples[frame] = [[encode(rgb) for rgb in pair] for pair in slots]
    return [asdict(v) for v in variants], samples


def _check_pixels(shard, index, expected):
    primary = []
    for slot, pair in enumerate(expected):
        views, _ = shard.views(index, slot, teacher=False)
        for camera, payload in enumerate(pair):
            with Image.open(io.BytesIO(payload)) as image:
                expected_chw = np.asarray(image)[::-1, ::-1].transpose(2, 0, 1)
                np.testing.assert_array_equal(views[camera], expected_chw)
        primary.append(views[0])
    if any(np.array_equal(x, primary[0]) for x in primary[1:]):
        raise ValueError(f"{shard.prompt} row {index}: perturbation left the primary view unchanged")


def _audit(folder: Path, meta: dict, demos: list[Demo], samples: dict):
    shard = Shard(folder, meta)
    offset = 0
    for demo in demos:
        end = offset + len(demo.actions)
        rows = shard.rows[offset:end]
        np.testing.assert_array_equal(rows["state"], demo.proprio)
        np.testing.assert_array_equal(rows["action"], demo.actions)
        np.testing.assert_array_equal(rows["last"], end - 1)
        offset = end
    addresses = shard.rows["images"]
    if offset != len(shard.rows) or np.any(addresses[..., 1] <= 0):
        raise ValueError(f"{folder}: invalid index")
    # Every unique image must be written once, in frame/slot/camera order.
    unique = np.ones(addresses.shape[:-1], dtype=bool)
    unique[:, 1:, 1] = addresses[:, 1:, 1, 0] != addresses[:, :1, 1, 0]
    starts, sizes = addresses[unique].T
    np.testing.assert_array_equal(starts + sizes, sizes.cumsum())
    if starts[-1] + sizes[-1] != meta["bytes"]:
        raise ValueError(f"{folder}: inconsistent byte count")
    for index, expected in samples.items():
        _check_pixels(shard, index, expected)
    if sha256(folder / "frames.bin") != meta["frames_sha256"]:
        raise ValueError(f"{folder}: written bytes differ from rendered bytes")


def _build_task(raw: Path, folder: Path, task: Task, settings: dict) -> dict:
    episodes = read_episodes(raw, task)
    with h5py.File(task.hdf5(raw), "r") as f, open_scene(task) as scene:
        demos, skipped = match_demos(f["data"], episodes)
        if settings["smoke"]:
            demos = demos[:1]
        rows = np.empty(sum(len(d.actions) for d in demos), dtype=ROW)
        records, samples = [], {}
        offset = 0
        with (folder / "frames.bin").open("wb", buffering=4 << 20) as stream:
            writer = FrameWriter(stream)
            for demo in demos:
                end = offset + len(demo.actions)
                section = rows[offset:end]
                section["state"], section["action"], section["last"] = demo.proprio, demo.actions, end - 1
                variants, checks = _render(task, demo, f["data"][demo.name], scene, settings["seed"], section, writer)
                samples.update({offset + frame: views for frame, views in checks.items()})
                records.append(
                    {"name": demo.name, "episode": demo.episode, "start": offset, "end": end, "variants": variants}
                )
                offset = end
            stream.flush()
            os.fsync(stream.fileno())
    np.save(folder / "index.npy", rows, allow_pickle=False)
    meta = {
        "key": task.key,
        "prompt": task.prompt,
        "frames": len(rows),
        "demos": len(records),
        "bytes": writer.pos,
        "index_sha256": sha256(folder / "index.npy"),
        "frames_sha256": writer.digest.hexdigest(),
        "checked_frames": len(samples),
    }
    _audit(folder, meta, demos, samples)
    write_json(folder / "task.json", dict(settings=settings, meta=meta, records=records, **skipped))
    return meta


def build_task(raw: Path, dest: Path, task: Task, settings: dict) -> dict:
    target = dest / task.key
    if target.exists():
        record = json.loads((target / "task.json").read_text())
        meta = record["meta"]
        if (
            record["settings"] != settings
            or meta["key"] != task.key
            or meta["index_sha256"] != sha256(target / "index.npy")
            or meta["frames_sha256"] != sha256(target / "frames.bin")
        ):
            raise ValueError(f"{target}: stale or damaged shard")
    else:
        target.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            meta = _build_task(raw, Path(tmp), task, settings)
            Path(tmp).rename(target)
    with (target / "frames.bin").open("rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    print(f"{task.key}  {meta['demos']} demonstrations  {meta['frames']} frames", flush=True)
    return {**meta, "task_sha256": sha256(target / "task.json")}


def _worker(devices):
    sys.path.insert(0, os.environ["LIBERO_HOME"])
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(devices.get())
    cv2.setNumThreads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="one demonstration per suite")
    args = parser.parse_args()
    if not 1 <= args.gpus <= args.workers:
        parser.error("expected 1 <= gpus <= workers")
    machine = Machine.read(args.config)
    output = machine.output_root / "smoke_cache" if args.smoke else machine.data
    env = machine.environment()
    env.update(environment(machine.libero_home, machine.cache_root / "render", env["PYTHONPATH"]))
    os.environ.update(env)
    selected = tasks(machine.raw)
    if args.smoke:
        selected = selected[::10]
    settings = {
        "format": FORMAT,
        "cameras": list(CAMERAS),
        "side": SIDE,
        "quality": QUALITY,
        "variants": VARIANTS,
        "seed": 42,
        "smoke": args.smoke,
    }
    ctx = mp.get_context("spawn")
    devices = ctx.Queue()
    for rank in range(args.workers):
        devices.put(rank % args.gpus)
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_worker, initargs=(devices,)) as pool:
        jobs = [pool.submit(build_task, machine.raw, output, task, settings) for task in selected]
        results = [job.result() for job in jobs]
    meta = dict(**settings, tasks=results, frames=sum(t["frames"] for t in results))
    path = output / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != meta:
            raise ValueError(f"{path}: the published cache has changed. Build into a fresh data directory")
    else:
        write_json(path, meta)
    print(f"Verified {meta['frames']} frames at {path}  sha256={sha256(path)}")


if __name__ == "__main__":
    main()
