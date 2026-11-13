#!/usr/bin/env bash
# Serve a checkpoint on every GPU, run LIBERO actors against the servers, stop.
#
#   bash scripts/opsd/with_servers.sh CKPT MODULE [module args...]
#   bash scripts/opsd/with_servers.sh RUN/round0/sft/final opsd.collect --eval --results RUN/eval/r0
#
# Each actor gets --port (its GPU's server) and, for opsd.collect, --worker (a name for its
# results file). Actor count is GPUS * ACTORS_PER_GPU; simulation is the bottleneck, so the
# servers batch: every server collects the requests that arrive within BATCH_WINDOW_MS into one
# forward, and the actors claim episodes from one shared claim directory, so no actor ever idles
# while another still has work.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_libero
CKPT=$1; MODULE=$2; shift 2
[ -f "${CKPT}/model.safetensors" ] || { echo "no model.safetensors in ${CKPT}" >&2; exit 2; }
ACTORS=$((GPUS * ACTORS_PER_GPU))
MAX_BATCH=${MAX_BATCH:-16}
BATCH_WINDOW_MS=${BATCH_WINDOW_MS:-3}
LOGS=${LOGS:-${RUN}/logs/$(basename "$(dirname "${CKPT}")")_$(date +%m%d_%H%M%S)}
mkdir -p "${LOGS}"

PIDS=()
cleanup() { for pid in "${PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done; }
trap cleanup EXIT

SERVERS=()
for gpu in $(seq 0 $((GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=${gpu} "${OPENPI_PY}" -m opsd.serve --ckpt "${CKPT}" --port $((BASE_PORT + gpu)) \
        --max-batch "${MAX_BATCH}" --batch-window-ms "${BATCH_WINDOW_MS}" --attn "${ATTN:-sdpa}" \
        > "${LOGS}/server_${gpu}.log" 2>&1 &
    SERVERS+=($!); PIDS+=($!)
done
for gpu in $(seq 0 $((GPUS - 1))); do
    port=$((BASE_PORT + gpu))
    for _ in $(seq 1 900); do
        (echo > "/dev/tcp/127.0.0.1/${port}") 2>/dev/null && break
        kill -0 "${SERVERS[$gpu]}" 2>/dev/null || { echo "server ${gpu} died, see ${LOGS}/server_${gpu}.log" >&2; exit 1; }
        sleep 2
    done
done
echo "--- ${GPUS} servers up (${CKPT}); ${ACTORS} actors of ${MODULE}; logs ${LOGS}"

ACTOR_PIDS=()
for actor in $(seq 0 $((ACTORS - 1))); do
    WORKER_ARGS=()
    case "${MODULE}" in
        opsd.collect | opsd.rescue_probe) WORKER_ARGS=(--worker "${actor}") ;;
    esac
    MUJOCO_EGL_DEVICE_ID=$((actor % GPUS)) "${LIBERO_PY}" -m "${MODULE}" "$@" \
        --port $((BASE_PORT + actor % GPUS)) ${WORKER_ARGS[@]+"${WORKER_ARGS[@]}"} \
        > "${LOGS}/actor_${actor}.log" 2>&1 &
    ACTOR_PIDS+=($!); PIDS+=($!)
done
# A heartbeat: one episode takes tens of seconds, so without this a 20-minute collect or a
# 30-minute evaluation looks like a hang (the actors only log when they finish an episode).
HB_DIR=""
_prev=""
for _arg in "$@"; do
    case "${_prev}" in
        --out | --results) HB_DIR=$(dirname "${_arg}") ;;
    esac
    _prev="${_arg}"
done
unset _prev _arg
if [ -n "${HB_DIR}" ]; then
    (
        while kill -0 "${ACTOR_PIDS[0]}" 2>/dev/null; do
            sleep 30
            kill -0 "${ACTOR_PIDS[0]}" 2>/dev/null || break
            printf '    [%s] %s episodes done | %s claims\n' "$(date +%H:%M:%S)" \
                "$(cat "${HB_DIR}"/results_*.jsonl "${HB_DIR}"/results.jsonl 2>/dev/null | wc -l)" \
                "$(ls "${HB_DIR}"/claims 2>/dev/null | wc -l)"
        done
    ) &
fi

failed=0
for pid in "${ACTOR_PIDS[@]}"; do wait "${pid}" || failed=$((failed + 1)); done
[ "${failed}" -eq 0 ] || { echo "${failed} actor(s) failed; rerun to resume (see ${LOGS})" >&2; exit 1; }
