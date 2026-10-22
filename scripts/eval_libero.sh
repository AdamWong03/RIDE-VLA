#!/usr/bin/env bash
# LIBERO evaluation: policy server (this env) + LIBERO client (LIBERO env).
#
# Fill CKPT, LIBERO_HOME and LIBERO_PYTHON in .env (see .env.example), then:
#   bash scripts/eval_libero.sh
#
# Optional: TASK_SUITE_NAME, NUM_TRIALS_PER_TASK, GPU_ID, PORT.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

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
TASK_SUITE_NAME=${TASK_SUITE_NAME:-libero_10}
NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-50}

if [ -z "${CKPT}" ] || [ -z "${LIBERO_HOME}" ]; then
    echo "Set CKPT and LIBERO_HOME in .env (see .env.example)." >&2
    exit 1
fi

export PYTHONPATH="${REPO_ROOT}:${STARVLA_DIR}:${PYTHONPATH:-}"
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
fi
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID="${GPU_ID}"
export DS_ACCELERATOR=cuda

cd "${REPO_ROOT}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PY}" -m ride_vla.serve \
    --ckpt_path "${CKPT}" --port "${PORT}" --use_bf16 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT

# Wait for the policy server to accept connections.
for _ in $(seq 1 120); do
    if (echo > "/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then break; fi
    sleep 2
done

STARVLA_DIR="${STARVLA_DIR}" \
CKPT="${CKPT}" \
LIBERO_HOME="${LIBERO_HOME}" \
LIBERO_PYTHON="${LIBERO_PYTHON}" \
HOST=127.0.0.1 \
PORT="${PORT}" \
TASK_SUITE_NAME="${TASK_SUITE_NAME}" \
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK}" \
    bash "${STARVLA_DIR}/examples/simBenchmarks/LIBERO/eval_files/eval_libero.sh"
