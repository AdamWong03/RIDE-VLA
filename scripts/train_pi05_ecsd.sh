#!/usr/bin/env bash
# pi0.5 + ECSD on LIBERO.
#
#   bash scripts/train_pi05_ecsd.sh          # full run (8 GPUs by default)
#   bash scripts/train_pi05_ecsd.sh smoke    # 1-GPU 20-step wiring check
#
# Requires a StarVLA-keyed pi0.5 checkpoint:
#   python tools/convert_lerobot_pi05.py --config configs/libero_pi05_ecsd.yaml \
#       --checkpoint playground/Pretrained_Models/pi05_libero_base \
#       --output openpi_converted_protocol/pi05_libero_starvla/model.safetensors
#
# Machine paths come from .env (see .env.example); training parameters are fixed.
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

CONFIG=${REPO_ROOT}/configs/libero_pi05_ecsd.yaml
PI05_CKPT=${PI05_CKPT:-${REPO_ROOT}/openpi_converted_protocol/pi05_libero_starvla/model.safetensors}
PI05_TOKENIZER=${PI05_TOKENIZER:-playground/Pretrained_Models/paligemma-3b-pt-224-tokenizer/tokenizer.model}
DATA_ROOT=${DATA_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}
PARAPHRASE_BANK=${PARAPHRASE_BANK:-RIDE_VLA/data/processed_instructions.json}
RUN_ROOT_DIR=${RUN_ROOT_DIR:-playground/Checkpoints}

RUN_ID=LIBERO_pi05_ecsd
NUM_GPUS=${NUM_GPUS:-8}
# Measured: a full fine-tune (student + frozen teacher + DeepSpeed's fp32 master
# copy and ZeRO-2 optimizer state) does not fit in 45 GiB per GPU at batch 1 with
# only two processes. 8x80 GiB is the intended target; on 48 GiB cards keep this at
# 2 or lower and raise gradient accumulation instead.
BATCH=${BATCH:-2}
GRAD_ACCUM=${GRAD_ACCUM:-1}
MAX_STEPS=30000
SAVE_INTERVAL=10000
EVAL_INTERVAL=100
LOGGING_FREQUENCY=100
FREEZE_MODULES=ecsd_teacher
MAIN_PROCESS_PORT=29502

if [ "${MODE}" = "smoke" ]; then
    RUN_ROOT_DIR=${REPO_ROOT}/playground/Checkpoints
    RUN_ID=smoke_pi05
    NUM_GPUS=${SMOKE_NUM_GPUS:-1}
    BATCH=1
    MAX_STEPS=20
    SAVE_INTERVAL=20
    LOGGING_FREQUENCY=1
    # ZeRO-2 keeps a gradient partition buffer per process and, with a single
    # process, shards nothing: the full 3.3B student (params + grads + optimizer
    # state) plus the frozen 3.3B teacher does not fit in 45 GiB. With one GPU the
    # check therefore freezes the backbone so gradients only reach the action expert,
    # while the joint forward, evidence distillation, EMA and checkpoint save still
    # run. Two 48 GiB cards are *also* not enough for the unfrozen path (measured
    # OOM); use SMOKE_NUM_GPUS=4 or more to exercise that.
    if [ "${NUM_GPUS}" = "1" ]; then
        FREEZE_MODULES=ecsd_teacher,vlm
    fi
fi

if [ ! -f "${PI05_CKPT}" ]; then
    echo "Missing converted pi0.5 checkpoint: ${PI05_CKPT}" >&2
    echo "Run tools/convert_lerobot_pi05.py first (see the header of this script)." >&2
    exit 1
fi
if [ ! -f "${PI05_TOKENIZER}" ]; then
    echo "Missing paligemma tokenizer.model: ${PI05_TOKENIZER}" >&2
    exit 1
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
export WANDB_MODE=${WANDB_MODE:-offline}
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
fi
export DS_ACCELERATOR=cuda
# pi0.5 pushes a 700+ token prefix through 18 eagerly-attended layers, and the
# ZeRO-2 gradient partition buffer is one large contiguous chunk; keep the allocator
# from fragmenting around it.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

cd "${REPO_ROOT}"
mkdir -p "${RUN_ROOT_DIR}/${RUN_ID}"
cp "$0" "${RUN_ROOT_DIR}/${RUN_ID}/"

WANDB_ARGS=(--wandb_project "${WANDB_PROJECT:-RIDE_VLA}")
if [ -n "${WANDB_ENTITY:-}" ]; then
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
    --framework.tokenizer.model_path "${PI05_TOKENIZER}" \
    --framework.paraphrase_bank "${PARAPHRASE_BANK}" \
    --datasets.vla_data.data_root_dir "${DATA_ROOT}" \
    --datasets.vla_data.per_device_batch_size "${BATCH}" \
    --trainer.pretrained_checkpoint "${PI05_CKPT}" \
    --trainer.freeze_modules "${FREEZE_MODULES}" \
    --trainer.max_train_steps "${MAX_STEPS}" \
    --trainer.save_interval "${SAVE_INTERVAL}" \
    --trainer.eval_interval "${EVAL_INTERVAL}" \
    --trainer.logging_frequency "${LOGGING_FREQUENCY}" \
    --trainer.is_resume true \
    --run_root_dir "${RUN_ROOT_DIR}" \
    --run_id "${RUN_ID}" \
    "${WANDB_ARGS[@]}"
