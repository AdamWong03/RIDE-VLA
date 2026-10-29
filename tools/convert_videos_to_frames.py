"""Pre-decode a LeRobot dataset's mp4s into a per-episode .npy frame store.

Why
---
LIBERO's LeRobot videos are AV1 and every training sample opens a decoder for one
frame per camera. On this stack that is not just slow (23 ms/fetch) but unsafe:
libdav1d spawns a thread pool per avcodec context that is never joined on close, so
a DataLoader worker leaks ~25 threads and ~10 MB RSS per sample and the loader starts
printing `[Errno 12] Cannot allocate memory` after a few hundred steps.

A frame store replaces "open mp4, seek, decode" with one mmap read: ~0.2 ms per
sample, no decoder, no thread churn, byte-identical pixels (RGB24, same as the
torchvision_av path).

Layout (mirrors the videos/ tree, so the loader can map one to the other):

    <frame_store_root>/<suite>/videos/chunk-000/observation.images.image/episode_000000.npy

Usage
-----
    python tools/convert_videos_to_frames.py \
        --data_root "$DATA_ROOT" \
        --frame_root "$FRAME_ROOT" \
        --workers 32

    # then: datasets.vla_data.frame_store_root=$FRAME_ROOT
    #       (or frame_root=<dataset root> to write next to the mp4s)

Budget: 4 LIBERO suites = 273,465 frames = ~54 GiB of uint8 (196 KB/frame at
256x256) and a few minutes on 32 cores, since AV1 decode is ~0.4 ms/frame.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    import av
except ImportError:  # pragma: no cover
    raise SystemExit("PyAV is required: pip install av")


def decode_episode(mp4: Path) -> np.ndarray:
    """All frames of one mp4 as (T, H, W, 3) uint8 RGB -- exactly what torchvision_av returns."""
    container = av.open(str(mp4))
    try:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    finally:
        container.close()
    if not frames:
        raise RuntimeError(f"no video frames decoded from {mp4}")
    return np.stack(frames)


def convert_one(job: tuple[str, str]) -> tuple[str, int, float, str]:
    mp4 = Path(job[0])
    dst = Path(job[1])
    if dst.exists():
        return str(dst), 0, 0.0, ""
    t0 = time.perf_counter()
    try:
        frames = decode_episode(mp4)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".tmp.npy")  # np.save keeps a .npy suffix as-is
        np.save(tmp, frames, allow_pickle=False)
        tmp.replace(dst)
    except Exception as exc:  # corrupt/truncated mp4: leave it to the mp4 fallback path
        return str(dst), 0, time.perf_counter() - t0, f"{mp4}: {type(exc).__name__}: {exc}"
    return str(dst), int(len(frames)), time.perf_counter() - t0, ""


def plan(data_root: Path, frame_root: Path, suites: list[str], limit: int | None) -> list[tuple[str, str]]:
    jobs = []
    for suite in suites:
        suite_dir = data_root / suite
        if not suite_dir.is_dir():
            print(f"skip missing suite {suite_dir}", file=sys.stderr)
            continue
        for mp4 in sorted(suite_dir.glob("videos/**/*.mp4")):
            rel = mp4.relative_to(suite_dir)
            jobs.append((str(mp4), str(frame_root / suite / rel.with_suffix(".npy"))))
    if limit is not None:
        jobs = jobs[:limit]
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True, help="LeRobot root holding the suite directories")
    ap.add_argument("--frame_root", required=True, help="where the .npy tree is written (may equal --data_root)")
    ap.add_argument("--suites", nargs="+", default=None, help="suite dir names; default: every libero_* suite")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 4))
    ap.add_argument("--limit", type=int, default=None, help="only convert the first N episodes (smoke test)")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    frame_root = Path(args.frame_root)
    suites = args.suites or sorted(p.name for p in data_root.glob("libero_*") if p.is_dir())
    jobs = plan(data_root, frame_root, suites, args.limit)
    if not jobs:
        print("nothing to convert", file=sys.stderr)
        return 1
    already = sum(1 for _mp4, dst in jobs if Path(dst).exists())
    print(f"{len(jobs)} episodes across {len(suites)} suites ({already} already converted), "
          f"{args.workers} workers -> {frame_root}", flush=True)

    from multiprocessing import Pool

    t0 = time.perf_counter()
    done = frames = 0
    bytes_written = 0
    failures: list[str] = []
    with Pool(args.workers) as pool:
        for dst, n_frames, _dt, error in pool.imap_unordered(convert_one, jobs, chunksize=4):
            done += 1
            frames += n_frames
            if error:
                failures.append(error)
            elif dst and Path(dst).exists():
                bytes_written += Path(dst).stat().st_size
            if done % 200 == 0 or done == len(jobs):
                rate = frames / max(time.perf_counter() - t0, 1e-9)
                print(
                    f"  {done}/{len(jobs)} episodes, {frames} frames "
                    f"({rate:.0f} frames/s, {bytes_written/2**30:.1f} GiB, {len(failures)} failed)",
                    flush=True,
                )
    print(f"done in {time.perf_counter()-t0:.1f}s -> {frame_root}", flush=True)
    if failures:
        print(f"\n{len(failures)} episode(s) could not be decoded and will fall back to mp4:", flush=True)
        for line in failures:
            print(f"  {line}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
