#!/usr/bin/env bash
# GRFD full 8-GPU finetune; standalone, leaves LIBERO_ecsd untouched.
# bash scripts/train_grfd.sh              # 50k steps
# bash scripts/train_grfd.sh smoke        # 1 GPU, 20 steps
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODE=${1:-full}
if [ -f "${REPO_ROOT}/.env" ]; then
  set -a; . "${REPO_ROOT}/.env"; set +a
fi
PY="${RIDEVLA_ENV:-${REPO_ROOT}/.venv}/bin/python"
ACCELERATE="${RIDEVLA_ENV:-${REPO_ROOT}/.venv}/bin/accelerate"
NUM_GPUS=8; BATCH=16; STEPS=50000; RUN_ID=LIBERO_grfd; FREEZE=grfd_teacher; SAVE_INTERVAL=10000
if [ "$MODE" = smoke ]; then
  NUM_GPUS=1; BATCH=1; STEPS=20; RUN_ID=smoke_grfd
  FREEZE=qwen_vl_interface,grfd_teacher; SAVE_INTERVAL=20
elif [ "$MODE" != full ]; then
  echo "Usage: $0 [full|smoke]" >&2; exit 2
fi
if [ -n "${LIBC_ENV:-}" ]; then
  export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
  export PATH="${LIBC_ENV}/bin:${PATH}"
fi
export DS_ACCELERATOR=cuda
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
cd "$REPO_ROOT"
"$ACCELERATE" launch \
 --config_file configs/deepspeed_zero2.yaml \
 --num_processes "$NUM_GPUS" --gradient_accumulation_steps 1 \
 --main_process_port 29531 \
 -m ride_vla.grfd_train \
 --config_yaml configs/libero_ecsd.yaml --grfd_yaml configs/grfd_override.yaml \
 --framework.qwenvl.base_vlm "${BASE_VLM:-playground/Pretrained_Models/Qwen3-VL-4B-Instruct-Action}" \
 --datasets.vla_data.data_root_dir "${DATA_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}" \
 --framework.paraphrase_bank "${PARAPHRASE_BANK:-RIDE_VLA/data/processed_instructions.json}" \
 --datasets.vla_data.per_device_batch_size "$BATCH" \
 --trainer.freeze_modules "$FREEZE" \
 --trainer.max_train_steps "$STEPS" --trainer.save_interval "$SAVE_INTERVAL" \
 --trainer.is_resume false \
 --run_root_dir "${RUN_ROOT_DIR:-playground/Checkpoints}" --run_id "$RUN_ID"
