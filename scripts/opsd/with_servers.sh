#!/usr/bin/env bash
# Serve a checkpoint on every GPU, run a sharded LIBERO actor module against the servers, stop.
#
#   bash scripts/opsd/with_servers.sh CKPT MODULE [module args...]
#   bash scripts/opsd/with_servers.sh RUN/round0/sft/final opsd.collect --eval --results RUN/eval/r0
#
# Each actor gets --port (its GPU's server), --shard and --shards. Actor count is
# GPUS * ACTORS_PER_GPU; simulation, not the policy, is the bottleneck.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
CKPT=$1; MODULE=$2; shift 2
[ -f "${CKPT}/model.safetensors" ] || { echo "no model.safetensors in ${CKPT}" >&2; exit 2; }
ACTORS=$((GPUS * ACTORS_PER_GPU))
LOGS=${LOGS:-${RUN}/logs/$(basename "$(dirname "${CKPT}")")_$(date +%m%d_%H%M%S)}
mkdir -p "${LOGS}"

PIDS=()
cleanup() { for pid in "${PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done; }
trap cleanup EXIT

SERVERS=()
for gpu in $(seq 0 $((GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=${gpu} "${OPENPI_PY}" -m opsd.serve --ckpt "${CKPT}" --port $((BASE_PORT + gpu)) \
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
    MUJOCO_EGL_DEVICE_ID=$((actor % GPUS)) "${LIBERO_PY}" -m "${MODULE}" "$@" \
        --port $((BASE_PORT + actor % GPUS)) --shard "${actor}" --shards "${ACTORS}" \
        > "${LOGS}/actor_${actor}.log" 2>&1 &
    ACTOR_PIDS+=($!); PIDS+=($!)
done
failed=0
for pid in "${ACTOR_PIDS[@]}"; do wait "${pid}" || failed=$((failed + 1)); done
[ "${failed}" -eq 0 ] || { echo "${failed} actor(s) failed; rerun to resume (see ${LOGS})" >&2; exit 1; }
