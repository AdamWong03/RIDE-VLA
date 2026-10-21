#!/usr/bin/env bash
# ECSD LIBERO training (8 GPUs).
#
#   bash scripts/train_libero.sh          # full 50k-step run
#   bash scripts/train_libero.sh smoke    # 1-GPU 20-step check
#
# Machine paths are read from .env (see .env.example); training parameters
# are fixed below and are intentionally not environment variables.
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
PY="${ENV_PATH}/bin/python"
ACCELERATE="${ENV_PATH}/bin/accelerate"

CONFIG=${REPO_ROOT}/configs/libero_ecsd.yaml
BASE_VLM=${BASE_VLM:-playground/Pretrained_Models/Qwen3-VL-4B-Instruct-Action}
DATA_ROOT=${DATA_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}
PARAPHRASE_BANK=${PARAPHRASE_BANK:-RIDE_VLA/data/processed_instructions.json}

RUN_ROOT_DIR=${RUN_ROOT_DIR:-playground/Checkpoints}
RUN_ID=LIBERO_ecsd
NUM_GPUS=8
BATCH=16
GRAD_ACCUM=1
MAX_STEPS=50000
SAVE_INTERVAL=10000
EVAL_INTERVAL=100
LOGGING_FREQUENCY=100
FREEZE_MODULES=ecsd_teacher
MAIN_PROCESS_PORT=29501
WANDB_PROJECT=${WANDB_PROJECT:-RIDE_VLA}
WANDB_ENTITY=${WANDB_ENTITY:-}

if [ "${MODE}" = "smoke" ]; then
    RUN_ROOT_DIR=${REPO_ROOT}/playground/Checkpoints
    RUN_ID=smoke
    NUM_GPUS=1
    BATCH=1
    GRAD_ACCUM=1
    MAX_STEPS=20
    SAVE_INTERVAL=20
    FREEZE_MODULES=qwen_vl_interface,ecsd_teacher
fi

export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export CUDA_LAUNCH_BLOCKING=1
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=10000
export NCCL_SOCKET_TIMEOUT_MS=360000
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_TRIM_THRESHOLD_=131072
export WANDB_MODE=offline
# Newer libstdc++/ffmpeg from the conda `bin` env (fixes the uv CPython abort).
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
fi
export DS_ACCELERATOR=cuda

cd "${REPO_ROOT}"
mkdir -p "${RUN_ROOT_DIR}/${RUN_ID}"
cp "$0" "${RUN_ROOT_DIR}/${RUN_ID}/"

WANDB_ARGS=(--wandb_project "${WANDB_PROJECT}")
if [ -n "${WANDB_ENTITY}" ]; then
    WANDB_ARGS+=(--wandb_entity "${WANDB_ENTITY}")
fi

"${ACCELERATE}" launch \
    --config_file "${REPO_ROOT}/configs/deepspeed_zero2.yaml" \
    --num_processes "${NUM_GPUS}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --main_process_port "${MAIN_PROCESS_PORT}" \
    -m ride_vla.train \
    --config_yaml "${CONFIG}" \
    --framework.train_variant ecsd \
    --framework.qwenvl.base_vlm "${BASE_VLM}" \
    --framework.paraphrase_bank "${PARAPHRASE_BANK}" \
    --datasets.vla_data.data_root_dir "${DATA_ROOT}" \
    --datasets.vla_data.per_device_batch_size "${BATCH}" \
    --trainer.freeze_modules "${FREEZE_MODULES}" \
    --trainer.max_train_steps "${MAX_STEPS}" \
    --trainer.save_interval "${SAVE_INTERVAL}" \
    --trainer.eval_interval "${EVAL_INTERVAL}" \
    --trainer.logging_frequency "${LOGGING_FREQUENCY}" \
    --trainer.is_resume true \
    --run_root_dir "${RUN_ROOT_DIR}" \
    --run_id "${RUN_ID}" \
    "${WANDB_ARGS[@]}"
