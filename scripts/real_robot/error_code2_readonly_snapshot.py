#!/usr/bin/env python3
"""Read-only diagnosis snapshot for JetCobot error code 2.

Only pymycobot getter/query methods are exposed through a strict allowlist.
The script refuses to run if another local process holds the serial device.
It never calls clear_error_information(), motion commands, configuration
setters, servo release/focus, calibration, or limit setters.
"""
import argparse
import glob
import json
import math
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone

# Strict allowlist of pymycobot MyCobot methods used below. All map to
# read-only protocol queries in pymycobot 3.4.6 (verified from source).
ALLOWED_QUERY_METHODS = {
    "get_robot_version": "ROBOT_VERSION(0x01)",
    "get_system_version": "SOFTWARE_VERSION(0x02)",
    "get_basic_version": "GET_BASIC_VERSION",
    "get_robot_id": "GET_ROBOT_ID",
    "is_power_on": "IS_POWER_ON(0x12)",
    "is_controller_connected": "IS_CONTROLLER_CONNECTED(0x14)",
    "is_paused": "IS_PAUSED(0x27)",
    "is_moving": "IS_MOVING(0x2B)",
    "get_fresh_mode": "GET_FRESH_MODE(0x17)",
    "get_error_information": "GET_ERROR_INFO(0x07)",
    "read_next_error": "READ_NEXT_ERROR(0x15)",
    "get_angles": "GET_ANGLES(0x20)",
    "get_angles_coords": "GET_ANGLES_COORDS(0xD5)",
    "get_coords": "GET_COORDS(0x23)",
    "get_encoders": "GET_ENCODERS(0x3D)",
    "get_encoder": "GET_ENCODER(0x3B)",
    "get_joint_min_angle": "GET_JOINT_MIN_ANGLE(0x4A)",
    "get_joint_max_angle": "GET_JOINT_MAX_ANGLE(0x4B)",
    "is_servo_enable": "IS_SERVO_ENABLE(0x50)",
    "is_all_servo_enable": "IS_ALL_SERVO_ENABLE(0x51)",
    "get_servo_status": "GET_SERVO_STATUS(0xE4)",
    "get_servo_temps": "GET_SERVO_TEMPS(0xE5)",
    "get_servo_currents": "GET_SERVO_CURRENTS(0xE2)",
    "get_servo_voltages": "GET_SERVO_VOLTAGES(0xE3)",
    "get_gripper_value": "GET_GRIPPER_VALUE",
}


def iso_now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def find_serial_holders(dev_path):
    resolved = os.path.realpath(dev_path)
    names = {dev_path, resolved, os.path.basename(resolved)}
    holders = []
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            target = os.readlink(fd)
        except Exception:
            continue
        base = os.path.basename(target)
        if target in names or base == os.path.basename(resolved) or "ttyUSB1" in target:
            pid = fd.split("/")[2]
            cmd = ""
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\x00", b" ").decode("utf-8", "replace")
            except Exception:
                pass
            holders.append({"fd": fd, "pid": int(pid), "target": target, "cmdline": cmd})
    return holders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/mycobot")
    ap.add_argument("--baud", type=int, default=1000000)
    ap.add_argument("--polls", type=int, default=3)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--out", default="/tmp/error2_readonly_snapshot.json")
    args = ap.parse_args()

    import pymycobot
    from pymycobot.mycobot import MyCobot
    from pymycobot.common import ProtocolCode
    import serial

    holders_before = find_serial_holders(args.port)
    if holders_before:
        print(json.dumps({"blocked": "serial device held by other process(es)", "holders": holders_before}, indent=2))
        return 2

    resolved = os.path.realpath(args.port)
    stat_info = os.stat(resolved)
    result = {
        "schema": "jetcobot-error2-readonly-snapshot/1",
        "purpose": "Read-only diagnosis of JetCobot error code 2; no motion or clear command sent",
        "started_at": iso_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pymycobot_module_version": getattr(pymycobot, "__version__", None),
        "pymycobot_module_file": getattr(pymycobot, "__file__", None),
        "serial_module_version": getattr(serial, "__version__", None),
        "port": args.port,
        "port_resolved": resolved,
        "serial_holders_before": holders_before,
        "allowed_query_methods": ALLOWED_QUERY_METHODS,
        "protocol_constants": {
            name: getattr(ProtocolCode, name)
            for name in ["GET_ERROR_INFO", "CLEAR_ERROR_INFO", "IS_SERVO_ENABLE", "GET_JOINT_MIN_ANGLE", "GET_JOINT_MAX_ANGLE", "GET_ENCODERS", "GET_ANGLES"]
            if hasattr(ProtocolCode, name)
        },
    }

    mc = None
    write_log = []
    try:
        mc = MyCobot(args.port, args.baud, timeout=0.5, debug=False, thread_lock=True)
        orig_write = mc._write

        def logged_write(command, *a, **k):
            try:
                flat = [int(x) if isinstance(x, int) else ord(x) for x in command]
            except Exception:
                flat = list(command)
            write_log.append({"t": time.time(), "frame_hex": [f"{b:02x}" for b in flat], "cmd_byte": flat[3] if len(flat) > 3 else None})
            return orig_write(command, *a, **k)

        mc._write = logged_write

        def call(name, *fargs):
            if name not in ALLOWED_QUERY_METHODS:
                raise RuntimeError(f"blocked non-allowlisted method: {name}")
            before = len(write_log)
            rec = {"timestamp": iso_now(), "epoch": time.time(), "method": name, "args": list(fargs)}
            try:
                fn = getattr(mc, name)
                val = fn(*fargs)
                rec["ok"] = True
                rec["value"] = val
                if isinstance(val, float) and not math.isfinite(val):
                    rec["value_json_note"] = "non-finite float"
                # frames emitted by this call
                rec["sent_frames_hex"] = [w["frame_hex"] for w in write_log[before:]]
                rec["sent_cmd_bytes"] = [w["cmd_byte"] for w in write_log[before:]]
            except Exception as e:
                rec["ok"] = False
                rec["error"] = f"{type(e).__name__}: {e}"
                rec["sent_frames_hex"] = [w["frame_hex"] for w in write_log[before:]]
                rec["sent_cmd_bytes"] = [w["cmd_byte"] for w in write_log[before:]]
            return rec

        # One-time device/status/firmware reads
        setup = {}
        for name in [
            "get_robot_version", "get_system_version", "get_basic_version", "get_robot_id",
            "is_power_on", "is_controller_connected", "is_paused", "is_moving", "get_fresh_mode",
            "get_error_information", "read_next_error", "get_gripper_value",
        ]:
            setup[name] = call(name)

        # Firmware joint limits (pymycobot query API)
        limits = {}
        for j in range(1, 7):
            limits[str(j)] = {
                "get_joint_min_angle": call("get_joint_min_angle", j),
                "get_joint_max_angle": call("get_joint_max_angle", j),
            }
        setup["joint_limits"] = limits

        # Servo enable state and servo status queries
        servo = {"per_joint_enable": {}, "all_servo_enable": call("is_all_servo_enable")}
        for j in range(1, 7):
            servo["per_joint_enable"][str(j)] = call("is_servo_enable", j)
        servo["get_servo_status"] = call("get_servo_status")
        servo["get_servo_temps"] = call("get_servo_temps")
        servo["get_servo_currents"] = call("get_servo_currents")
        servo["get_servo_voltages"] = call("get_servo_voltages")
        setup["servo"] = servo

        # Detailed single-joint encoder reads (plus batch get_encoders in polls)
        setup["single_encoders"] = {str(j): call("get_encoder", j) for j in range(1, 7)}

        result["setup_queries"] = setup

        polls = []
        for idx in range(max(1, args.polls)):
            p = {"index": idx, "started_at": iso_now(), "started_epoch": time.time()}
            for name in ["get_error_information", "read_next_error", "is_moving", "is_paused", "get_angles", "get_angles_coords", "get_encoders", "is_all_servo_enable"]:
                p[name] = call(name)
            polls.append(p)
            if idx + 1 < max(1, args.polls):
                time.sleep(max(0.0, args.interval))
        result["polls"] = polls

        # Audit all outgoing frames: ensure only allowlisted query command bytes observed.
        expected_cmd_bytes = {
            getattr(ProtocolCode, n) for n in [
                "ROBOT_VERSION", "SOFTWARE_VERSION", "GET_BASIC_VERSION", "GET_ROBOT_ID",
                "IS_POWER_ON", "IS_CONTROLLER_CONNECTED", "IS_PAUSED", "IS_MOVING", "GET_FRESH_MODE",
                "GET_ERROR_INFO", "READ_NEXT_ERROR", "GET_GRIPPER_VALUE", "GET_ANGLES",
                "GET_ANGLES_COORDS", "GET_COORDS", "GET_ENCODERS", "GET_ENCODER",
                "GET_JOINT_MIN_ANGLE", "GET_JOINT_MAX_ANGLE", "IS_SERVO_ENABLE", "IS_ALL_SERVO_ENABLE",
                "GET_SERVO_STATUS", "GET_SERVO_TEMPS", "GET_SERVO_CURRENTS", "GET_SERVO_VOLTAGES",
            ] if hasattr(ProtocolCode, n)
        }
        observed = sorted({w["cmd_byte"] for w in write_log if w["cmd_byte"] is not None})
        result["write_audit"] = {
            "total_frames_sent": len(write_log),
            "observed_cmd_bytes": observed,
            "observed_cmd_bytes_hex": [f"0x{b:02x}" for b in observed],
            "expected_query_cmd_bytes": sorted(expected_cmd_bytes),
            "non_query_cmd_bytes": sorted(set(observed) - expected_cmd_bytes),
            "clear_error_information_called": False,
            "motion_or_config_setter_called": False,
        }
    finally:
        if mc is not None:
            try:
                mc._serial_port.close()
            except Exception:
                pass
    result["finished_at"] = iso_now()
    result["serial_holders_after"] = find_serial_holders(args.port)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    # compact human summary to stdout
    setup = result.get("setup_queries", {})
    print(json.dumps({
        "out": args.out,
        "finished_at": result["finished_at"],
        "write_audit": result.get("write_audit"),
        "error_information": setup.get("get_error_information"),
        "read_next_error": setup.get("read_next_error"),
        "limits": {k: {m: v[m].get("value") for m in v} for k, v in setup.get("joint_limits", {}).items()},
        "servo": {k: (v.get("value") if isinstance(v, dict) and "value" in v else v) for k, v in setup.get("servo", {}).items() if k != "per_joint_enable"},
        "servo_enable": {k: v.get("value") for k, v in setup.get("servo", {}).get("per_joint_enable", {}).items()},
        "polls": [
            {"at": p["started_at"], "error": p["get_error_information"].get("value"), "next_error": p["read_next_error"].get("value"),
             "angles": p["get_angles"].get("value"), "encoders": p["get_encoders"].get("value"), "moving": p["is_moving"].get("value"),
             "paused": p["is_paused"].get("value"), "all_servo_enable": p["is_all_servo_enable"].get("value")}
            for p in result.get("polls", [])
        ],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
