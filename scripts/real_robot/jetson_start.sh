#!/usr/bin/env bash
# One-click Jetson-side startup for the three-camera distributed recording architecture.
# Runs the local dry-run/read-only service: wrist camera + robot state + joystick teleop +
# local recording + TimeSync responder + recording-control protocol.  No motion is enabled.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${NOSD_PYTHON:-python3}"
CONFIG="${NOSD_JETSON_CONFIG:-configs/real_robot/jetson_wrist.yaml}"
HOST="${NOSD_JETSON_BIND:-0.0.0.0}"
PORT="${NOSD_JETSON_PORT:-8766}"
ROOT="${NOSD_JETSON_ROOT:-runs/real_robot/jetson}"
PIDFILE="${NOSD_JETSON_PIDFILE:-/tmp/nosd_jetson_service.pid}"
mkdir -p "$(dirname "$PIDFILE")"
echo $$ > "$PIDFILE"
exec "$PY" -m real_robot jetson-service --config "$CONFIG" --host "$HOST" --port "$PORT" --root "$ROOT" "$@"
