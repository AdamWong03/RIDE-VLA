"""A task shard is a frame index and a contiguous stream of individually addressable JPEGs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from aefd.data.pairs import VARIANTS
from aefd.data.scene import CAMERAS, SIDE

FORMAT = "libero-dual"
QUALITY = 95
# Slot zero is clean. The other four slots can point back to the clean wrist.
ROW = np.dtype(
    [
        ("state", "<f4", (8,)),
        ("action", "<f4", (7,)),
        ("last", "<i4"),
        ("images", "<i8", (1 + VARIANTS, len(CAMERAS), 2)),
    ]
)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape != (SIDE, SIDE, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"invalid RGB frame {rgb.shape}, {rgb.dtype}")
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data


def decode(data: np.ndarray) -> np.ndarray:
    """OpenGL RGB → JPEG → policy CHW. Flip both spatial axes and convert BGR in one copy."""
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (SIDE, SIDE, 3):
        raise ValueError("corrupt camera frame")
    return bgr[::-1, ::-1, ::-1].transpose(2, 0, 1)


class FrameWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.pos = 0

    def write(self, slots, addresses) -> None:
        for slot, images in enumerate(slots):
            for camera, rgb in enumerate(images):
                if slot and rgb is slots[0][camera]:
                    addresses[slot, camera] = addresses[0, camera]
                    continue
                payload = encode(rgb)
                self.stream.write(payload)
                self.digest.update(payload)
                addresses[slot, camera] = self.pos, len(payload)
                self.pos += len(payload)


class Shard:
    def __init__(self, folder: Path, meta: dict):
        self.prompt = meta["prompt"]
        self.rows = np.load(folder / "index.npy", mmap_mode="r", allow_pickle=False)
        if self.rows.dtype != ROW or self.rows.shape != (meta["frames"],):
            raise ValueError(f"invalid dual-camera index {folder}")
        with (folder / "frames.bin").open("rb") as f:
            if os.fstat(f.fileno()).st_size != meta["bytes"]:
                raise ValueError(f"incorrect frame stream size {folder}")
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
            self.data = np.memmap(f, mode="r", dtype=np.uint8)

    def image(self, address) -> np.ndarray:
        start, size = address
        return decode(self.data[start : start + size])

    def views(self, index: int, variant: int, *, teacher: bool) -> tuple[np.ndarray, np.ndarray | None]:
        addresses = self.rows["images"][index]
        pixels = np.empty((len(CAMERAS), 3, SIDE, SIDE), dtype=np.uint8)
        reference = np.empty_like(pixels) if teacher else None
        for k, location in enumerate(addresses[variant]):
            pixels[k] = self.image(location)
            if teacher:
                original = addresses[0, k]
                reference[k] = pixels[k] if location[0] == original[0] else self.image(original)
        return pixels, reference


def manifest(root: Path) -> tuple[dict, str]:
    """Read the published inventory. Partial builds never publish this file."""
    contents = (root / "manifest.json").read_bytes()
    data = json.loads(contents)
    if (
        data["format"] != FORMAT
        or data["cameras"] != list(CAMERAS)
        or data["variants"] != VARIANTS
        or data["side"] != SIDE
        or data["quality"] != QUALITY
    ):
        raise ValueError(f"{root}: expected a dual-camera post-training cache")
    tasks = data["tasks"]
    if (
        not tasks
        or len({t["key"] for t in tasks}) != len(tasks)
        or sum(t["frames"] for t in tasks) != data["frames"]
        or data["frames"] <= 0
    ):
        raise ValueError(f"{root}: inconsistent task inventory")
    for t in tasks:
        key = Path(t["key"])
        if key.is_absolute() or ".." in key.parts or len(key.parts) != 2:
            raise ValueError(f"unexpected task path {key}")
    return data, hashlib.sha256(contents).hexdigest()
