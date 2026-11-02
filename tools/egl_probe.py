"""Probe the EGL device platform directly, with error codes, for headless MuJoCo.

`tools/check_egl.py` reports *whether* a device list exists; when contexts still fail,
this prints the raw EGL return values so the failure is attributable:

    python tools/egl_probe.py
    python tools/egl_probe.py --device 6        # the id robosuite/mujoco would use

It walks the same path as ``mujoco.egl.create_initialized_egl_device_display`` but with
ctypes (no PyOpenGL error translation), so every step reports:

* which ``libEGL.so.1`` the process actually loaded (glvnd loader),
* how many devices ``eglQueryDevicesEXT`` returns and their extension strings,
* ``eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, device, NULL)`` per device,
* the ``eglGetError()`` code after each call, plus ``eglInitialize``.

Compare a working host with a failing one; the first line that differs is the cause.
Exit code 0 when at least one device yields an initialized display.
"""

from __future__ import annotations

import argparse
import ctypes
import os

EGL_PLATFORM_DEVICE_EXT = 0x313F
EGL_EXTENSIONS = 0x3055
EGL_NO_DISPLAY = None
EGL_SUCCESS = 0x3000
EGL_NOT_INITIALIZED = 0x3001
EGL_BAD_PARAMETER = 0x300C

ERROR_NAMES = {
    0x3000: "EGL_SUCCESS",
    0x3001: "EGL_NOT_INITIALIZED",
    0x3002: "EGL_BAD_ACCESS",
    0x3003: "EGL_BAD_ALLOC",
    0x3004: "EGL_BAD_ATTRIBUTE",
    0x3005: "EGL_BAD_CONFIG",
    0x3006: "EGL_BAD_CONTEXT",
    0x3007: "EGL_BAD_CURRENT_SURFACE",
    0x3008: "EGL_BAD_DISPLAY",
    0x3009: "EGL_BAD_MATCH",
    0x300A: "EGL_BAD_NATIVE_PIXMAP",
    0x300B: "EGL_BAD_NATIVE_WINDOW",
    0x300C: "EGL_BAD_PARAMETER",
    0x300D: "EGL_BAD_SURFACE",
    0x300E: "EGL_CONTEXT_LOST",
}


def loaded_egl() -> str:
    with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "libEGL" in line and line.rstrip().endswith(".so.1"):
                return line.split()[-1]
    return "libEGL.so.1 (resolved by the loader; not visible in /proc/self/maps)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=None, help="only probe this EGL device index")
    ap.add_argument("--lib", default="libEGL.so.1",
                    help="EGL library to load. The default is the glvnd loader; pass the vendor "
                         "library (e.g. /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0) to bypass "
                         "glvnd and see whether the loader or the driver is failing")
    args = ap.parse_args()

    print(f"loaded libEGL : {loaded_egl()}")
    print(f"__EGL_VENDOR_LIBRARY_DIRS = {os.environ.get('__EGL_VENDOR_LIBRARY_DIRS', '<unset>')}")
    print(f"LD_LIBRARY_PATH (first 3)  = {os.environ.get('LD_LIBRARY_PATH', '').split(':')[:3]}")
    print(f"MUJOCO_GL = {os.environ.get('MUJOCO_GL', '<unset>')}   "
          f"MUJOCO_EGL_DEVICE_ID = {os.environ.get('MUJOCO_EGL_DEVICE_ID', '<unset>')}")

    print(f"EGL library   : {args.lib}")
    egl = ctypes.CDLL(args.lib)

    # A vendor library does not export every EGL entry point that the glvnd loader does
    # (libEGL_nvidia.so.0 has no eglGetError), so bind defensively and report '<unavailable>'.
    def bind(name, restype, argtypes):
        try:
            fn = getattr(egl, name)
        except AttributeError:
            return None
        fn.restype = restype
        fn.argtypes = argtypes
        return fn

    eglGetError = bind("eglGetError", ctypes.c_int, [])
    eglInitialize = bind("eglInitialize", ctypes.c_uint,
                         [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)])

    def err_name(code):
        if code is None:
            return "<unavailable>"
        return ERROR_NAMES.get(code, hex(code))

    # The EXT entry points are not exported by glvnd's libEGL.so.1; like mujoco's
    # egl_ext, resolve them through eglGetProcAddress, which is what dispatches to the
    # vendor library. If one of these comes back NULL, the loader has no vendor that
    # implements the extension -- a different failure than a vendor that refuses.
    eglGetProcAddress = bind("eglGetProcAddress", ctypes.c_void_p, [ctypes.c_char_p])

    def ext(name: str, restype, argtypes):
        # Try the plain symbol first (vendor libraries export the EGL entry points), then
        # eglGetProcAddress (glvnd only exposes EXT entry points that way).
        try:
            return ctypes.CFUNCTYPE(restype, *argtypes)(getattr(egl, name))
        except AttributeError:
            pass
        if eglGetProcAddress is None:
            print(f"{name} -> not exported and no eglGetProcAddress in this library")
            return None
        addr = eglGetProcAddress(name.encode())
        if not addr:
            print(f"{name} -> NULL (neither exported nor returned by eglGetProcAddress)")
            return None
        return ctypes.CFUNCTYPE(restype, *argtypes)(addr)

    eglQueryDevicesEXT = ext(
        "eglQueryDevicesEXT", ctypes.c_int,
        (ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)),
    )
    eglQueryDeviceStringEXT = ext(
        "eglQueryDeviceStringEXT", ctypes.c_char_p, (ctypes.c_void_p, ctypes.c_int)
    )
    eglGetPlatformDisplayEXT = ext(
        "eglGetPlatformDisplayEXT", ctypes.c_void_p, (ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)
    )
    if eglQueryDevicesEXT is None or eglGetPlatformDisplayEXT is None:
        print("Cannot probe: the loader does not expose the EGL device extension entry points.")
        return 1

    count = ctypes.c_int(0)
    ok = eglQueryDevicesEXT(0, None, ctypes.byref(count))
    print(f"\neglQueryDevicesEXT(count) -> ok={ok} devices={count.value} "
          f"err={err_name(eglGetError() if eglGetError else None)}")
    if count.value <= 0:
        print("No EGL devices: the loader found no NVIDIA vendor library "
              "(__EGL_VENDOR_LIBRARY_DIRS / vendor json / libEGL_nvidia.so.0).")
        return 1

    devices = (ctypes.c_void_p * count.value)()
    eglQueryDevicesEXT(count.value, devices, ctypes.byref(count))
    indices = range(count.value) if args.device is None else [args.device]
    initialised = 0
    for i in indices:
        if not 0 <= i < count.value:
            print(f"device {i}: out of range (0..{count.value - 1})")
            continue
        ext = eglQueryDeviceStringEXT(devices[i], EGL_EXTENSIONS) if eglQueryDeviceStringEXT else None
        display = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, devices[i], None)
        err = eglGetError() if eglGetError else None
        major, minor = ctypes.c_int(0), ctypes.c_int(0)
        init = None
        if display:
            init = eglInitialize(display, ctypes.byref(major), ctypes.byref(minor)) if eglInitialize else None
            init_err = eglGetError() if eglGetError else None
        else:
            init_err = None
        status = "OK" if (display and init == 1) else "FAIL"
        initialised += status == "OK"
        print(f"device {i}: display={'yes' if display else 'NO_DISPLAY'} "
              f"getPlatformDisplay_err={err_name(err)} "
              f"init={init} (EGL {major.value}.{minor.value}, "
              f"err={err_name(init_err)}) -> {status}")
        if ext:
            print(f"           device extensions: {ext.decode(errors='replace')[:200]}")
        else:
            print("           device extensions: <none>")

    print(f"\n{initialised}/{len(list(indices))} probed devices gave an initialised display")
    return 0 if initialised else 1


if __name__ == "__main__":
    raise SystemExit(main())
