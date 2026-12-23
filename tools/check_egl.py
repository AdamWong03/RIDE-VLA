"""Inspect EGL devices and bind a context on the selected GPU."""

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
    if not n or not info["renderer"]:
        print("Check the NVIDIA driver and __EGL_VENDOR_LIBRARY_DIRS on the rendering node.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
