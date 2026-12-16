#!/usr/bin/env bash
# Gracefully stop the Jetson service started by jetson_start.sh (SECOND/TERM only, no SIGKILL).
set -euo pipefail
PIDFILE="${NOSD_JETSON_PIDFILE:-/tmp/nosd_jetson_service.pid}"
if [ ! -f "$PIDFILE" ]; then
  echo "Jetson service pid file not found ($PIDFILE); already stopped."
  exit 0
fi
pid="$(cat "$PIDFILE" 2>/dev/null || true)"
if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
  rm -f "$PIDFILE"
  echo "Removed invalid pid file ($PIDFILE)."
  exit 0
fi
if [ ! -d "/proc/$pid" ]; then
  rm -f "$PIDFILE"
  echo "Jetson service pid $pid is not running; removed stale pid file."
  exit 0
fi
if ! tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "real_robot jetson-service"; then
  echo "PID $pid is not a real_robot jetson-service process; refusing to signal it." >&2
  exit 1
fi
kill -TERM "$pid"
for _ in $(seq 1 50); do
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PIDFILE"
    echo "Stopped Jetson service pid $pid."
    exit 0
  fi
  sleep 0.1
done
echo "Jetson service pid $pid did not exit within 5s; leaving it running (no SIGKILL)." >&2
exit 1
