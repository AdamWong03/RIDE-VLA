#!/usr/bin/env bash
# Entry script for a cluster (k8s job) pod: prepares the fresh machine, then runs
# the pi0.5 + ECSD training job. Give the job this path as the script to run.
#
#   bash scripts/cluster_train_pi05.sh           # full run: 8 GPUs x 30k steps
#   bash scripts/cluster_train_pi05.sh smoke     # 20-step wiring check (1 GPU)
#
#   bash scripts/cluster_train_pi05.sh --batch 8 --steps 100000
#   bash scripts/cluster_train_pi05.sh --dry-run # print the resolved config, don't train
#
# Options (all forwarded as environment overrides to scripts/train_pi05_ecsd.sh,
# which owns every training parameter; machine paths come from `.env`):
#   --gpus N  --batch N  --steps N  --save-interval N  --run-id ID  --config PATH
#
# `--config` picks the recipe (default configs/libero_pi05_ecsd.yaml); the ECSD-v2 (A)
# run is `--config configs/libero_pi05_ecsd_v2_visual.yaml`, whose yaml `run_id` becomes
# the run directory unless --run-id overrides it.
# Anything else (`smoke`) is passed through as a positional argument.
#
# Why the step budget needs choosing rather than inheriting: openpi's `pi05_libero`
# recipe is 30000 steps at a **global batch of 256** (7.7M samples); StarVLA keeps
# the same sample budget as 120000 steps at a global batch of 64. This launcher
# defaults to 8 GPUs x 4 = 32, which on the 273,465-frame LIBERO mixture is 3.5
# epochs (0.96M samples) at 30000 steps -- about 3-5 h on 8x H800.
# Gradient accumulation is not an option on this stack -- ZeRO-2 asserts on
# `no_sync`, see the guard in scripts/train_pi05_ecsd.sh.
#
# Before a full run, measure the real s/it and peak memory (~10 min, and BATCH 8
# is the only thing worth probing because it doubles the sample budget):
#   bash scripts/cluster_train_pi05.sh --batch 4 --steps 20 --save-interval 1000 \
#        --run-id probe_pi05_b4
#   bash scripts/cluster_train_pi05.sh --batch 8 --steps 20 --save-interval 1000 \
#        --run-id probe_pi05_b8
#
# No `conda activate`, and this script does not touch conda: the eval and train
# scripts run the repo's uv venv through absolute paths, and both that venv and its
# CPython live on NFS. The image's conda env is only a source of shared libraries
# (libstdc++, ffmpeg) through LD_LIBRARY_PATH.
#
# What a fresh pod lacks, and where this script gets it (all on NFS):
#   - the /nfs/ofs-* mounts. They are *not* mounted by default and every artifact
#     path in `.env` is on them, so the job is launched through
#     /nfs/volume-93-2/shengrenren_i/research/any.sh, which mounts
#     ofs-llm-ssd / ofs-llab-hdd / ofs-llab-cold and then execs this file.
#     That launcher must stay the job's --scriptPath; this file cannot bootstrap
#     itself onto a mount it cannot see yet.
#   - newer libstdc++/ffmpeg than the image: ${LIBC_ENV}/lib on LD_LIBRARY_PATH.
#     Without it the image's libstdc++ turns any C++ exception crossing the torch
#     boundary into a bare `Aborted` with no traceback (see docs/PI05.md).
#   - a writable HOME for the wandb (offline) / triton / inductor caches, if the
#     entry point runs without one.
#
# Restart behaviour: the run root is on ofs-llab-cold and the trainer is launched
# with is_resume=true, so a killed job continues from the last save_interval
# checkpoint instead of starting over. A pod therefore carries no state, but it
# does carry the run forward as long as RUN_ID stays LIBERO_pi05_ecsd.
set -euo pipefail

REPO=/nfs/ofs-llm-ssd/user/shengrenren_i/research/RIDE-VLA
LIBC_ENV=/nfs/ofs-llm-ssd/user/shengrenren_i/envs/bin

DRYRUN=0
FORWARD=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --gpus|--batch|--steps|--save-interval|--run-id|--config)
            [ "$#" -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }
            case "$1" in
                --gpus) NUM_GPUS=$2 ;; --batch) BATCH=$2 ;;
                --steps) MAX_STEPS=$2 ;;
                --save-interval) SAVE_INTERVAL=$2 ;; --run-id) RUN_ID=$2 ;;
                --config) CONFIG=$2 ;;
            esac
            shift 2 ;;
        --dry-run) DRYRUN=1; shift ;;
        -*) echo "unknown option: $1 (see the header of this script)" >&2; exit 2 ;;
        *) FORWARD+=("$1"); shift ;;
    esac
done
export NUM_GPUS=${NUM_GPUS:-8} BATCH=${BATCH:-4} \
       MAX_STEPS=${MAX_STEPS:-30000} SAVE_INTERVAL=${SAVE_INTERVAL:-10000}
if [ -n "${RUN_ID:-}" ]; then export RUN_ID; fi
if [ -n "${CONFIG:-}" ]; then export CONFIG; fi
# Pre-decoded frame store (tools/convert_videos_to_frames.py). Strongly recommended:
# without it every sample opens an AV1 decoder and libdav1d leaks threads until the
# loader dies with "[Errno 12] Cannot allocate memory".
if [ -n "${FRAME_ROOT:-}" ]; then export FRAME_ROOT; fi

export HOME="${HOME:-/tmp}"
export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
export PATH="${LIBC_ENV}/bin:${REPO}/.venv/bin:${PATH}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
# DataLoader workers fork: keep the tokenizer/processor from spawning threads that
# cannot survive the fork (StarVLA's LIBERO transform goes through HF processors).
export TOKENIZERS_PARALLELISM=false

echo "=== $(hostname) $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
git -C "${REPO}" log --oneline -1
echo

# Fail loudly on the pod, not 30 minutes into model construction.
if [ ! -x "${REPO}/.venv/bin/python" ]; then
    echo "Missing venv: ${REPO}/.venv -- is /nfs/ofs-llm-ssd mounted?" >&2
    exit 1
fi
"${REPO}/.venv/bin/python" - <<'EOF'
import torch
print(f"torch {torch.__version__}  cuda {torch.version.cuda}  "
      f"gpus {torch.cuda.device_count()}")
EOF
echo

echo "train: ${NUM_GPUS} gpus x batch ${BATCH} = $((NUM_GPUS * BATCH)) global, ${MAX_STEPS} steps (${SAVE_INTERVAL}/save), run_id ${RUN_ID:-<from config>}, config ${CONFIG:-configs/libero_pi05_ecsd.yaml}" >&2
echo >&2

if [ "${DRYRUN}" = "1" ]; then
    echo "--dry-run: not launching" >&2
    exit 0
fi

cd "${REPO}"
exec bash "${REPO}/scripts/train_pi05_ecsd.sh" ${FORWARD[@]+"${FORWARD[@]}"}
