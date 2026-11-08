#!/usr/bin/env bash
# Let a frozen teacher attempt perturbed starts and store what it completes.
# Method: docs/CERTIFIED_SD.md
#
#   # measure first: what can the teacher do, and where does it fail? (no episodes written)
#   bash scripts/generate_certified_cache.sh --ckpt CKPT --teacher-id gen1 --out DIR/probe \
#       --probe --repeats 5 --taus 1.0,1.5 --quota 20
#   python tools/summarize_teacher_probe.py --out DIR/probe
#
#   # then generate
#   bash scripts/generate_certified_cache.sh --ckpt CKPT --teacher-id gen1 --out DIR/gen1
#
# Topology, same as the evaluation scripts: one batched policy server per GPU, several actor
# processes per GPU. Throughput is set by MuJoCo + EGL, not by the policy. Re-running with the
# same --out continues from each actor's manifest.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_PRE_CKPT=${CKPT:-}; _PRE_LIBERO_HOME=${LIBERO_HOME:-}
if [ -f "${REPO_ROOT}/.env" ]; then
    set -a; . "${REPO_ROOT}/.env"; set +a
fi
[ -n "${_PRE_CKPT}" ] && CKPT=${_PRE_CKPT}
[ -n "${_PRE_LIBERO_HOME}" ] && LIBERO_HOME=${_PRE_LIBERO_HOME}

ENV_PATH=${RIDEVLA_ENV:-${REPO_ROOT}/.venv}
PY=${LIBERO_PYTHON:-${ENV_PATH}/bin/python}
LIBC_ENV=${LIBC_ENV:-}
STARVLA_DIR=${REPO_ROOT}/third_party/starVLA

CKPT=${CKPT:-}; OUT=""; TEACHER_ID=""
GPUS=8; ACTORS_PER_GPU=5; BASE_PORT=6800; MAX_BATCH=8; DRYRUN=0
ACTOR_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --ckpt) CKPT=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --teacher-id) TEACHER_ID=$2; shift 2 ;;
        --gpus) GPUS=$2; shift 2 ;;
        --actors-per-gpu) ACTORS_PER_GPU=$2; shift 2 ;;
        --base-port) BASE_PORT=$2; shift 2 ;;
        --dry-run) DRYRUN=1; shift ;;
        *) ACTOR_ARGS+=("$1"); shift ;;   # forwarded to tools/generate_certified_episodes.py
    esac
done
if [ -z "${CKPT}" ] || [ -z "${OUT}" ] || [ -z "${TEACHER_ID}" ] || [ -z "${LIBERO_HOME:-}" ]; then
    echo "need --ckpt, --out, --teacher-id, and LIBERO_HOME (in .env)" >&2
    exit 2
fi
ACTORS=$((GPUS * ACTORS_PER_GPU))

PATCH=${REPO_ROOT}/patches/starVLA-local-changes.patch
if [ -n "$(git -C "${STARVLA_DIR}" status --porcelain)" ]; then
    echo "third_party/starVLA has local changes; using them as-is" >&2
elif ! git -C "${STARVLA_DIR}" apply --reverse --check "${PATCH}" 2>/dev/null; then
    git -C "${STARVLA_DIR}" apply "${PATCH}"
fi

export PYTHONPATH="${LIBERO_HOME}:${STARVLA_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID DS_ACCELERATOR=cuda OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
    [ -d "${LIBC_ENV}/share/glvnd/egl_vendor_nvidia.d" ] && \
        export __EGL_VENDOR_LIBRARY_DIRS="${LIBC_ENV}/share/glvnd/egl_vendor_nvidia.d"
fi

LOG_DIR=${OUT}/logs
SERVER_ARGS=(
    --ckpt_path "${CKPT}" --use_bf16 --framework_name PI05Intent
    --max_batch "${MAX_BATCH}" --batch_window_ms 15 --compile 1 --compile_mode reduce-overhead --warmup 1
    --config_override "framework.image_keys=[base_0_rgb,left_wrist_0_rgb]"
    --config_override "framework.max_token_len=150"
)
actor_command() {
    echo "tools/generate_certified_episodes.py --out ${OUT} --teacher-id ${TEACHER_ID}" \
         "--port $((BASE_PORT + $1 % GPUS)) --shard $1 --shards ${ACTORS} ${ACTOR_ARGS[*]:-}"
}
if [ "${DRYRUN}" = "1" ]; then
    echo "${GPUS} server(s) on ports ${BASE_PORT}..$((BASE_PORT + GPUS - 1)), ${ACTORS} actor(s)"
    for actor in 0 $((ACTORS - 1)); do echo "  ${PY} $(actor_command "${actor}")"; done
    exit 0
fi
mkdir -p "${LOG_DIR}"

ALL_PIDS=()
cleanup() { for pid in "${ALL_PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done; }
trap cleanup EXIT

cd "${REPO_ROOT}"
SERVER_PIDS=()
for gpu in $(seq 0 $((GPUS - 1))); do
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -m ride_vla.serve "${SERVER_ARGS[@]}" --port $((BASE_PORT + gpu)) \
        > "${LOG_DIR}/server_gpu${gpu}.log" 2>&1 &
    SERVER_PIDS+=($!); ALL_PIDS+=($!)
done
echo "--- waiting for ${GPUS} server(s) ---"
for gpu in $(seq 0 $((GPUS - 1))); do
    port=$((BASE_PORT + gpu))
    for _ in $(seq 1 1200); do
        (echo > "/dev/tcp/127.0.0.1/${port}") 2>/dev/null && break
        kill -0 "${SERVER_PIDS[$gpu]}" 2>/dev/null || break
        sleep 2
    done
    if ! kill -0 "${SERVER_PIDS[$gpu]}" 2>/dev/null; then
        echo "server on GPU ${gpu} died (is port ${port} taken? see ${LOG_DIR}/server_gpu${gpu}.log)" >&2
        tail -20 "${LOG_DIR}/server_gpu${gpu}.log" >&2 || true
        exit 1
    fi
done

ACTOR_PIDS=()
for actor in $(seq 0 $((ACTORS - 1))); do
    # shellcheck disable=SC2046
    MUJOCO_EGL_DEVICE_ID=$((actor % GPUS)) "${PY}" $(actor_command "${actor}") \
        > "${LOG_DIR}/actor_${actor}.log" 2>&1 &
    ACTOR_PIDS+=($!); ALL_PIDS+=($!)
done
echo "--- ${ACTORS} actor(s) running; logs in ${LOG_DIR} ---"
failed=0
for pid in "${ACTOR_PIDS[@]}"; do wait "${pid}" || failed=$((failed + 1)); done
if [ "${failed}" -gt 0 ]; then
    echo "${failed} actor(s) failed; re-running continues from their manifests" >&2
    exit 1
fi
"${PY}" "${REPO_ROOT}/tools/summarize_teacher_probe.py" --out "${OUT}"
