#!/usr/bin/env bash
# LIBERO-plus zero-shot evaluation: policy server (this env) + LIBERO-plus client.
#
# Fill CKPT and LIBERO_PLUS_HOME in .env (see .env.example), then:
#   bash scripts/eval_libero_plus.sh
#
# LIBERO-plus has ~10k tasks. Defaults below run one suite with one trial per
# task (thousands of rollouts); parallelize suites externally if needed.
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

# Upstream's LIBERO-plus client still calls the pre-refactor ModelClient API
# (policy_ckpt_path=...). Keep the pinned submodule pristine and apply the
# recorded patch once per checkout; skip when it is already applied.
CLIENT_PATCH="${REPO_ROOT}/third_party/patches/libero-plus-eval-client.patch"
if [ -f "${CLIENT_PATCH}" ] && ! git -C "${STARVLA_DIR}" apply --reverse --check "${CLIENT_PATCH}" 2>/dev/null; then
    git -C "${STARVLA_DIR}" apply "${CLIENT_PATCH}"
fi

CKPT=${CKPT:-}
LIBERO_HOME=${LIBERO_PLUS_HOME:-}
LIBERO_PYTHON=${LIBERO_PYTHON:-${ENV_PATH}/bin/python}
GPU_ID=${GPU_ID:-0}
PORT=${PORT:-6694}
TASK_SUITE_NAME=${TASK_SUITE_NAME:-libero_goal}
NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-1}
MAX_TASKS=${MAX_TASKS:--1}

if [ -z "${CKPT}" ] || [ -z "${LIBERO_HOME}" ]; then
    echo "Set CKPT and LIBERO_PLUS_HOME in .env (see .env.example)." >&2
    exit 1
fi

export PYTHONPATH="${LIBERO_HOME}:${STARVLA_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}/libero"
export LIBERO_HOME
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID="${GPU_ID}"
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
fi
export DS_ACCELERATOR=cuda

# Start the server from the repo root: the checkpoint config keeps the
# paraphrase bank as a repo-relative path.
cd "${REPO_ROOT}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PY}" -m ride_vla.serve \
    --ckpt_path "${CKPT}" --port "${PORT}" --use_bf16 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT

for _ in $(seq 1 900); do
    if (echo > "/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then break; fi
    sleep 2
done

MODEL_ROOT=$(echo "${CKPT}" | awk -F'/checkpoints/' '{print $1}')
FOLDER_NAME=$(echo "${CKPT}" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
OUT_DIR="${MODEL_ROOT}/results/libero_plus/${TASK_SUITE_NAME}/${FOLDER_NAME}"
LOG_DIR="${MODEL_ROOT}/results/libero_plus/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

( cd "${STARVLA_DIR}" && "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO-plus/eval_files/eval_libero.py \
    --args.pretrained-path "${CKPT}" \
    --args.host 127.0.0.1 \
    --args.port "${PORT}" \
    --args.task-suite-name "${TASK_SUITE_NAME}" \
    --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
    --args.max-tasks "${MAX_TASKS}" \
    --args.video-out-path "${OUT_DIR}" \
    --args.log-path "${LOG_DIR}" )
