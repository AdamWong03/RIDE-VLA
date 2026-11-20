"""Report whether EGL can see a GPU, and which renderer it lands on.

This is the check whose absence cost a 40-minute LIBERO-plus run: every one of the 40
client shards died with

    RuntimeError: The MUJOCO_EGL_DEVICE_ID environment variable must be an integer
    between 0 and -1 (inclusive), got 2.

which only means `eglQueryDevicesEXT()` returned an empty list -- the process was
rendering through mesa (`libEGL.so.1` from the NFS conda env on LD_LIBRARY_PATH) with
no NVIDIA vendor json, so there was no discrete device to index. `scripts/cluster_job.sh`
already encodes the fix (`__EGL_VENDOR_LIBRARY_DIRS` -> `.../glvnd/egl_vendor_nvidia.d`
for `--render gpu`); the eval scripts now do the same and call this tool first.

Usage:
    python tools/check_egl.py            # human readable
    python tools/check_egl.py --count    # just the device count (0 => no GPU EGL)
    python tools/check_egl.py --json     # machine readable

Exit code is 0 when at least one EGL device exists, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def probe() -> dict:
    info = {
        "egl_devices": None,
        "cuda_devices": None,
        "renderer": None,
        "error": None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "mujoco_egl_device_id": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        "egl_vendor_dirs": os.environ.get("__EGL_VENDOR_LIBRARY_DIRS"),
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "pyopengl_platform": os.environ.get("PYOPENGL_PLATFORM"),
    }
    try:
        from mujoco.egl import egl_ext as egl

        info["egl_devices"] = len(egl.eglQueryDevicesEXT())
    except Exception as exc:  # pragma: no cover - depends on the host image
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info

    if not info["egl_devices"]:
        return info

    # glGetString needs a *current* context: create a throwaway one on the selected
    # device (mujoco's GLContext binds to MUJOCO_EGL_DEVICE_ID) and ask for the renderer.
    try:
        import mujoco.egl as mjegl
        from OpenGL import GL

        ctx = mjegl.GLContext(64, 64)
        ctx.make_current()
        renderer = GL.glGetString(GL.GL_RENDERER)
        info["renderer"] = renderer.decode() if isinstance(renderer, bytes) else renderer
    except Exception as exc:
        info["error"] = f"renderer: {type(exc).__name__}: {exc}"

    try:
        import torch

        info["cuda_devices"] = torch.cuda.device_count()
    except Exception:
        pass
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true", help="print only the EGL device count")
    ap.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args(argv)

    info = probe()
    n = info["egl_devices"] or 0
    if args.count:
        print(n)
        return 0 if n else 1
    if args.json:
        print(json.dumps(info, default=str))
        return 0 if n else 1

    print(f"EGL devices      : {info['egl_devices']}")
    print(f"CUDA devices     : {info['cuda_devices']}")
    print(f"renderer         : {info['renderer']}")
    print(f"MUJOCO_GL        : {info['mujoco_gl']}  PYOPENGL_PLATFORM: {info['pyopengl_platform']}")
    print(f"EGL_ID / CVD     : {info['mujoco_egl_device_id']!r} / {info['cuda_visible_devices']!r}")
    print(f"vendor dirs      : {info['egl_vendor_dirs']}")
    if info["error"]:
        print(f"error            : {info['error']}")
    if not n:
        print(
            "\nNo EGL device: point __EGL_VENDOR_LIBRARY_DIRS at a directory that holds\n"
            "the NVIDIA vendor json (e.g. $LIBC_ENV/share/glvnd/egl_vendor_nvidia.d),\n"
            "or render with --render cpu (llvmpipe, ~13x slower).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
