#!/usr/bin/env bash
# How this repository trains, started directly. The shape is docs/ECSD.md §4.1.3:
#
#   global 64 for 30,000 steps   1.92M samples, 8 rows per rank on eight cards
#   --action-horizon 10          the chunk length the entry predicts
#   5e-5 held after warmup       `CosineDecaySchedule(peak_lr=decay_lr=5e-5)` with warmup 10,000
#   AdamW 0.9/0.95, wd 1e-10, clip 1.0
#
#   bash scripts/train.sh calibrate            # Gate C: 50 steps, then runs/calib/grad_share.json
#   bash scripts/train.sh aefd8 aefd           # the distillation arm, weight from that report
#   bash scripts/train.sh fm8   fm             # the paired-FM control, --aefd-weight 0
#   STEPS=6 bash scripts/train.sh smoke fm     # the same pipeline, short enough to babysit
#
# Argument 1 is the output directory under `runs/`; argument 2 is the objective. Everything a
# machine owns is read from the environment rather than written here, because a checkpoint, a pair
# cache and a statistics file are properties of a disk:
#
#   ECSD_INIT        PyTorch checkpoint directory holding model.safetensors   (required)
#   ECSD_NORM_STATS  LIBERO quantile statistics, both --norm-stats and        (required)
#                    --dataset-stats: §4.1.2 forbids two conversions of the
#                    same dataset, and `space.validate_norm_stats` enforces it
#   ECSD_PAIRS       the same-state pair cache                                (required)
#   ECSD_CACHE       root for the per-rank compile caches (default ./runs/.cache)
#   DISCRETE_STATE   1 to put the state in the prompt (a model path as well, one contract),
#                    0 to leave it out, unset to follow OpenPI's pi05_libero entry (out)
#   PYTHON           interpreter with torch and this package (default python)
#   GPUS             processes to start (default: every visible card)
#
# `TAG` names the calibration report under `runs/$TAG/grad_share.json`, default `calib`.
set -euo pipefail

MODE=${1:?mode: calibrate | <arm> <objective>}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
PYTHON=${PYTHON:-python}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)}
GPUS=${GPUS:-1}
PORT=${MASTER_PORT:-29531}
TAG=${TAG:-calib}

: "${ECSD_INIT:?set ECSD_INIT to a PyTorch checkpoint directory}"
: "${ECSD_NORM_STATS:?set ECSD_NORM_STATS to the LIBERO norm_stats.json}"
: "${ECSD_PAIRS:?set ECSD_PAIRS to the same-state pair cache}"
[ -f "$ECSD_INIT/model.safetensors" ] || { echo "ERROR: $ECSD_INIT/model.safetensors is missing" >&2; exit 2; }
[ -f "$ECSD_NORM_STATS" ] || { echo "ERROR: $ECSD_NORM_STATS is missing" >&2; exit 2; }
[ -d "$ECSD_PAIRS" ] || { echo "ERROR: $ECSD_PAIRS is missing" >&2; exit 2; }

export ECSD_CACHE=${ECSD_CACHE:-$REPO/runs/.cache}
export PYTHONPATH=$REPO:$REPO/third_party/openpi/src:${PYTHONPATH:-}
mkdir -p "$ECSD_CACHE"

# The caches are per rank (see scripts/rank_cache_env.py) and this directory is where they live.
launch() {
    "$PYTHON" -m torch.distributed.run --rdzv-backend c10d \
        --rdzv-endpoint "127.0.0.1:$PORT" --nproc-per-node "$GPUS" \
        "$HERE/rank_cache_env.py" "$@"
}

SHAPE=(
    --norm-stats "$ECSD_NORM_STATS"
    --dataset-stats "$ECSD_NORM_STATS"
    --data "$ECSD_PAIRS"
    --batch "${BATCH:-64}"
    --accum "${ACCUM:-1}"
    --action-horizon 10
    --lr 5e-5
    --min-lr 5e-5
    --warmup "${WARMUP:-10000}"
    --clip 1.0
    --log-every "${LOG_EVERY:-20}"
    --save-every "${SAVE_EVERY:-5000}"
)

STATE_ARGS=()
case "${DISCRETE_STATE:-}" in
    1|true|True) STATE_ARGS=(--discrete-state) ;;
    0|false|False) STATE_ARGS=(--no-discrete-state) ;;
    "") ;;
    *) echo "ERROR: DISCRETE_STATE must be 0, 1 or unset, got '$DISCRETE_STATE'" >&2; exit 2 ;;
esac

case "$MODE" in
    calibrate)
        # 50 steps, no optimiser step and no EMA movement; writes runs/$TAG/grad_share.json and exits
        launch --init "$ECSD_INIT" "${SHAPE[@]}" \
            --out "$REPO/runs/$TAG" --calibrate-grad-share "${CALIBRATE_STEPS:-50}" "${STATE_ARGS[@]}"
        ;;
    *)
        ARM=$MODE
        OBJECTIVE=${2:?objective: aefd | fm}
        REPORT=$REPO/runs/$TAG/grad_share.json
        case "$OBJECTIVE" in
            aefd)
                [ -f "$REPORT" ] || { echo "ERROR: $REPORT is missing; run 'train.sh calibrate' first" >&2; exit 2; }
                OBJECTIVE_ARGS=(--aefd-calibration "$REPORT")
                ;;
            fm)
                OBJECTIVE_ARGS=(--aefd-weight 0)
                ;;
            *)
                echo "ERROR: objective must be aefd or fm, got '$OBJECTIVE'" >&2
                exit 2
                ;;
        esac
        launch --init "$ECSD_INIT" "${SHAPE[@]}" \
            --out "$REPO/runs/$ARM" --steps "${STEPS:-30000}" "${STATE_ARGS[@]}" "${OBJECTIVE_ARGS[@]}"
        ;;
esac
