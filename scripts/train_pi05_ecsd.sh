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
ACCELERATE="${ACCELERATE:-${ENV_PATH}/bin/accelerate}"

# CONFIG selects the recipe; everything else in this script is shared. The ECSD-v2 (A)
# run is `CONFIG=configs/libero_pi05_ecsd_v2_visual.yaml bash scripts/train_pi05_ecsd.sh`.
# The paired-flow arm (no teacher, dual-view FM + one-sided SD) is
# `CONFIG=configs/libero_pi05_paired_flow_sd.yaml bash scripts/train_pi05_ecsd.sh`;
# it needs a `self_distillation.weight`, and `0.0` is the paired-FM control
# (docs/PAIRED_FLOW_SD.md §4).
CONFIG=${CONFIG:-${REPO_ROOT}/configs/libero_pi05_ecsd.yaml}
# The yaml's `framework.train_variant` is authoritative; this override exists only
# because older runs pinned the variant here. Leave VARIANT empty for new configs.
VARIANT=${VARIANT:-}
# Self-distillation weight for `train_variant: paired_flow_sd`. Empty = trust the yaml
# (which ships 0.0, the paired-FM control arm). Size it from a calibration run:
# docs/PAIRED_FLOW_SD.md §4.
SD_WEIGHT=${SD_WEIGHT:-}
if [ ! -f "${CONFIG}" ]; then
    echo "Missing config: ${CONFIG}" >&2
    exit 1
fi
PI05_CKPT=${PI05_CKPT:-${REPO_ROOT}/openpi_converted_protocol/pi05_libero_starvla/model.safetensors}
PI05_TOKENIZER=${PI05_TOKENIZER:-playground/Pretrained_Models/paligemma-3b-pt-224-tokenizer/tokenizer.model}
DATA_ROOT=${DATA_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}
# Optional pre-decoded frame store (tools/convert_videos_to_frames.py). Without it
# every sample opens an AV1 decoder, and libdav1d leaks ~25 threads + ~10 MB per
# fetch (see docs/PI05.md), which is what made the loader print "[Errno 12] Cannot
# allocate memory". Leave unset to train straight from the mp4s.
export FRAME_ROOT=${FRAME_ROOT:-}
PARAPHRASE_BANK=${PARAPHRASE_BANK:-RIDE_VLA/data/processed_instructions_verified.json}
RUN_ROOT_DIR=${RUN_ROOT_DIR:-playground/Checkpoints}

# ---- Level-1 physical-state expansion (share 0 = the arm is unchanged) ----
# The rollouts run inside the training processes, one pool per task per rank, so the pod
# needs a working EGL device and LIBERO importable. Without this the first forward dies
# with a sampler error, which is what we want -- but only after the job has started, so
# set it up here.
STATE_SHARE=${STATE_SHARE:-0.0}
STATE_MIX=${STATE_MIX:-robot_init:1.0,object_layout:0.0}
STATE_TASKS=${STATE_TASKS:-2}
STATE_MAX_TASKS=${STATE_MAX_TASKS:-8}
STATE_RESOLUTION=${STATE_RESOLUTION:-224}
STATE_RENDER=${STATE_RENDER-camera,lighting,background}
STATE_VARIANTS=${STATE_VARIANTS:-2}
STATE_CACHE=${STATE_CACHE:-}
STATE_STATISTICS=${STATE_STATISTICS:-}
STATE_OVERRIDES=()
if awk "BEGIN{exit !(${STATE_SHARE} > 0)}"; then
    LIBERO_HOME=${LIBERO_HOME:-/nfs/ofs-llm-ssd/user/shengrenren_i/research/LIBERO}
    export LIBERO_HOME
    export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}
    export MUJOCO_GL=${MUJOCO_GL:-egl}
    # Same vendor-json fix the eval scripts need: without it eglQueryDevicesEXT() returns
    # nothing and MuJoCo silently renders through mesa on the CPU.
    for vendor in "${LIBC_ENV:-}/share/glvnd/egl_vendor_nvidia.d" "${LIBC_ENV:-}/share/glvnd/egl_vendor.d"; do
        if [ -d "${vendor}" ]; then export __EGL_VENDOR_LIBRARY_DIRS="${vendor}"; break; fi
    done
    export PYTHONPATH="${LIBERO_HOME}:${REPO_ROOT}:${PYTHONPATH:-}"
    if [ -n "${STATE_CACHE}" ]; then
        STATE_OVERRIDES+=(--framework.physical_state.cache "${STATE_CACHE}")
    fi
    if [ -n "${STATE_STATISTICS}" ]; then
        STATE_OVERRIDES+=(--framework.physical_state.statistics "${STATE_STATISTICS}")
    fi
    STATE_OVERRIDES+=(
        --framework.physical_state.share "${STATE_SHARE}"
        --framework.physical_state.tasks_per_suite "${STATE_TASKS}"
        --framework.physical_state.max_tasks "${STATE_MAX_TASKS}"
        --framework.physical_state.resolution "${STATE_RESOLUTION}"
    )
    # mix: "robot_init:0.5,object_layout:0.5" -> two dotted overrides
    IFS=',' read -ra MIX_ENTRIES <<< "${STATE_MIX}"
    for entry in "${MIX_ENTRIES[@]}"; do
        if [ -n "${entry}" ]; then
            STATE_OVERRIDES+=("--framework.physical_state.mix.${entry%%:*}" "${entry##*:}")
        fi
    done
    # Level-2 re-render: "none" turns it off by handing the sampler an empty block
    if [ "${STATE_RENDER}" = "none" ]; then
        STATE_OVERRIDES+=(--framework.physical_state.render "{}")
    else
        STATE_OVERRIDES+=(--framework.physical_state.render.variants "${STATE_VARIANTS}")
        for category in camera lighting background; do
            probability=0.0
            case ",${STATE_RENDER}," in *",${category},"*) probability=1.0 ;; esac
            STATE_OVERRIDES+=(--framework.physical_state.render.category_probs.${category} "${probability}")
        done
    fi
    # Say the arm out loud: these reach the merged config and are copied into the run dir.
    echo "physical_state: ${STATE_OVERRIDES[*]}" >&2
fi

# Effective global batch is NUM_GPUS * BATCH. Both the step count and the batch size
# have to be chosen together: 30000 is openpi's number *for a global batch of 256*
# (see docs/PI05.md "Step budget"). The LIBERO mixture is 273,465 frames, so the
# shipped 8 x 4 = 32 gives 8546 steps/epoch and 30000 steps = 3.5 epochs = 0.96M
# samples; 8 x 2 = 16 would only reach 1.75 epochs in the same steps. Raising BATCH
# instead of MAX_STEPS is the only way to raise the sample budget -- GRAD_ACCUM
# cannot be used here, see the guard below.
# Default run id comes from the config it will train, so `--run_id` can never disagree
# with the yaml that the trainer copies into the run directory.
YAML_RUN_ID=$(sed -n 's/^run_id:[[:space:]]*//p' "${CONFIG}" | head -1)
RUN_ID=${RUN_ID:-${YAML_RUN_ID:-LIBERO_pi05_ecsd}}
NUM_GPUS=${NUM_GPUS:-8}
# 8 x 4 = global batch 32. Per-GPU budget at batch 4 (measured with the real
# student+teacher on one A6000, then ZeRO-2's share of fp32 master + Adam state
# added): ~36 of 80 GiB, so this is the largest batch that still leaves room for
# allocator fragmentation on H800/H100. Batch 8 also fits (~50 GiB) if a longer
# sample budget is wanted, but then 30k steps is 7 epochs instead of 3.5 -- see
# docs/PI05.md "Step budget" before changing it.
# On 48 GiB cards this must stay at 2 or lower.
BATCH=${BATCH:-4}
GRAD_ACCUM=${GRAD_ACCUM:-1}
MAX_STEPS=${MAX_STEPS:-30000}
SAVE_INTERVAL=${SAVE_INTERVAL:-10000}
EVAL_INTERVAL=${EVAL_INTERVAL:-500}
LOGGING_FREQUENCY=100
FREEZE_MODULES=${FREEZE_MODULES-ecsd_teacher}

# Gradient accumulation is a hard no on this stack, and it fails ~10 minutes in, after
# the model is built, so the check is here rather than in the trainer. With
# accelerator.gradient_accumulation_steps > 1, ride_vla/trainer.py's
# `accelerator.accumulate(model)` enters DeepSpeedEngine.no_sync() on every
# micro-batch that is not a step boundary, and ZeRO-2 asserts:
#   AssertionError: no_sync context manager is incompatible with gradient
#   partitioning logic of ZeRO stage 2
# Driving the micro-batches by hand instead would not be equivalent either: DeepSpeed
# scales the loss by its *own* gradient_accumulation_steps (configs/ds_config.yaml),
# and accelerate only skips optimizer.step() at non-boundary micro-batches, so the
# accumulated gradient would be a sum, not a mean -- an effective LR change.
# Raise the global batch with BATCH, or the sample budget with MAX_STEPS.
if [ "${GRAD_ACCUM}" != "1" ]; then
    echo "GRAD_ACCUM=${GRAD_ACCUM} is not supported with DeepSpeed ZeRO-2 (no_sync assertion)." >&2
    echo "Use BATCH (per-device) or MAX_STEPS to set the sample budget instead; see docs/PI05.md." >&2
    exit 2
fi

# Every run of this script used to hardcode 29502, so a second job landing on the same
# node -- or a rendezvous left behind by a killed one -- died before the model was
# even built with `TCPStore ... EADDRINUSE, port: 29502`. Ranks are all on one node,
# so probing a free port here is enough; set MAIN_PROCESS_PORT to pin a specific one.
if [ -z "${MAIN_PROCESS_PORT:-}" ]; then
    MAIN_PROCESS_PORT=$("${PY}" -c 'import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()')
fi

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
        FREEZE_MODULES=${FREEZE_MODULES:-ecsd_teacher,vlm}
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

# Semantics-preserving step speedups (see docs/PI05.md "Step speed"): the joint
# 18-layer stack is compiled with torch.compile, and attention/rope stay numerically
# equivalent. A/B with PI05_JOINT_COMPILE=0 or PI05_COMPILE_MODE=reduce-overhead.
export PI05_JOINT_COMPILE=${PI05_JOINT_COMPILE:-1}
export PI05_COMPILE_MODE=${PI05_COMPILE_MODE:-default}
export PI05_JOINT_ATTN=${PI05_JOINT_ATTN:-eager}

export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
# CUDA_LAUNCH_BLOCKING serialises every kernel launch, which also defeats NCCL's
# compute/communication overlap: ~4000-5000 launches per step at 1.1 s/step means
# 10-30 % of wall clock for a debugging aid. Keep it for `smoke`, where a bare
# SIGABRT without a traceback is otherwise unattributable.
if [ "${MODE}" = "smoke" ]; then
    export CUDA_LAUNCH_BLOCKING=1
fi
# NCCL_BLOCKING_WAIT and NCCL_ASYNC_ERROR_HANDLING are mutually exclusive (NCCL
# warns and falls back to a spin-wait); error handling is the one worth keeping.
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
    ${VARIANT:+--framework.train_variant "$VARIANT"} \
    ${SD_WEIGHT:+--framework.self_distillation.weight "$SD_WEIGHT"} \
    --framework.tokenizer.model_path "${PI05_TOKENIZER}" \
    --framework.paraphrase_bank "${PARAPHRASE_BANK}" \
    --datasets.vla_data.data_root_dir "${DATA_ROOT}" \
    --datasets.vla_data.frame_store_root "${FRAME_ROOT}" \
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
    ${STATE_OVERRIDES[@]+"${STATE_OVERRIDES[@]}"} \
    ${TRAIN_EXTRA_ARGS:-} \
    "${WANDB_ARGS[@]}"
