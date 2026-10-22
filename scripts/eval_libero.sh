#!/usr/bin/env bash
# Full LIBERO evaluation: one policy server, then all four standard suites.
#
#   bash scripts/eval_libero.sh          # 50 trials per task (benchmark protocol)
#   bash scripts/eval_libero.sh quick    # 5 trials per task
#
# Run it in a foreground terminal; no nohup/backgrounding.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODE=${1:-full}

if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${REPO_ROOT}/.env"
    set +a
fi

ENV_PATH=${RIDEVLA_ENV:-${REPO_ROOT}/.venv}
LIBC_ENV=${LIBC_ENV:-}
STARVLA_DIR="${REPO_ROOT}/third_party/starVLA"
PY="${ENV_PATH}/bin/python"

CKPT=${CKPT:-}
LIBERO_HOME=${LIBERO_HOME:-}
LIBERO_PYTHON=${LIBERO_PYTHON:-${ENV_PATH}/bin/python}
GPU_ID=${GPU_ID:-0}
PORT=${PORT:-6694}

TASK_SUITES="libero_spatial libero_object libero_goal libero_10"
NUM_TRIALS_PER_TASK=50
if [ "${MODE}" = "quick" ]; then
    NUM_TRIALS_PER_TASK=5
fi

if [ -z "${CKPT}" ] || [ -z "${LIBERO_HOME}" ]; then
    echo "Set CKPT and LIBERO_HOME in .env (see .env.example)." >&2
    exit 1
fi

export PYTHONPATH="${LIBERO_HOME}:${STARVLA_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID="${GPU_ID}"
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
fi
export DS_ACCELERATOR=cuda

MODEL_ROOT=$(echo "${CKPT}" | awk -F'/checkpoints/' '{print $1}')
FOLDER_NAME=$(echo "${CKPT}" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
LOG_DIR="${MODEL_ROOT}/results/logs"
mkdir -p "${LOG_DIR}"

# The policy server reads the checkpoint's config.yaml, which stores the
# paraphrase bank as a repo-relative path -> start it from the repo root.
cd "${REPO_ROOT}"

echo "=== policy server: ${CKPT} (GPU ${GPU_ID}, port ${PORT}) ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PY}" -m ride_vla.serve \
    --ckpt_path "${CKPT}" --port "${PORT}" --use_bf16 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT

echo "=== waiting for server ==="
for _ in $(seq 1 900); do
    if (echo > "/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then break; fi
    sleep 2
done

for SUITE in ${TASK_SUITES}; do
    echo
    echo "==================== ${SUITE} (${NUM_TRIALS_PER_TASK} trials/task) ===================="
    ( cd "${STARVLA_DIR}" && "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO/eval_files/eval_libero.py \
        --args.pretrained-path "${CKPT}" \
        --args.host 127.0.0.1 \
        --args.port "${PORT}" \
        --args.task-suite-name "${SUITE}" \
        --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
        --args.video-out-path "${MODEL_ROOT}/results/${SUITE}/${FOLDER_NAME}" ) \
        2>&1 | tee "${LOG_DIR}/${SUITE}.log"
done

echo
echo "==================== summary ===================="
grep -h "Total success rate" "${LOG_DIR}"/*.log || true
