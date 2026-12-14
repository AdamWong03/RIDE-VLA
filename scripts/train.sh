#!/usr/bin/env bash
# How the final method is trained, started directly. Shape: docs/experiments/2026-12-02-aefd-final-method.md §4.
#
#   bash scripts/train.sh calibrate aefd    # Gate C: 50 steps, writes runs/calib_aefd/grad_share.json
#   bash scripts/train.sh calibrate direct_vel
#   bash scripts/train.sh aefd              # the method: frozen expert + shared-expert distillation
#   bash scripts/train.sh frozen_fm         # frozen expert, FM only
#   bash scripts/train.sh direct_vel        # trainable expert, frozen-reference output distillation
#   bash scripts/train.sh full_fm           # trainable expert, FM only
#   bash scripts/train.sh continuous_ema --sd-target-share=0   --seed=42 --tag=_k4_fm_s42
#   bash scripts/train.sh continuous_ema --sd-target-share=0.2 --seed=42 --tag=_k4_sd_s42
#
# The four arms are the 2x2 of §6.2: {freeze, train} x {FM, distillation}. The two distilling arms
# take their weight from a calibration report measured for the *same* expert freeze and clean-row
# mix; the trainer refuses a report measured under anything else, so each arm gets its own.
#
# A machine's paths come from the environment rather than from this file: a checkpoint, a pair
# cache and a statistics file are properties of a disk, not of the recipe.
#
#   ECSD_INIT        released pi05_libero_jax2pt PyTorch checkpoint   (required)
#   ECSD_NORM_STATS  LIBERO quantile norm_stats.json                  (required)
#   ECSD_PAIRS       the same-state pair cache                        (required)
#   ECSD_PARAPHRASES verified paraphrase bank, enables --paraphrase-prob 0.5   (optional)
#   ECSD_CACHE       root for the per-rank compile caches (default ./runs/.cache)
#   CALIB_TAG        suffix for the calibration report an arm reads, when it differs from RUN_TAG:
#                    a calibration measures the initialisation and the clean-row mix, not the step
#                    budget, so a 30k rerun of a 10k arm reuses the same report
#   TASK_WARMUP      continuous mode: official-stream steps before the paired stream (0 = off)
#   OFFICIAL_DATA    continuous mode: root holding the official LIBERO LeRobot suites
#   SD_RAMP          continuous mode: paired steps over which lambda ramps 0 -> lambda_max
#   SD_STOP_STEP     continuous SD development option: stop after N updates (0 = full duration)
#   SD_TARGET_SHARE  continuous mode: 0.2 for SD (default), 0 for matched augmented FM
#   SEED             training seed (default 42)
#   SD_CALIBRATE_STEPS  continuous mode: effective batches measured at the boundary (50)
#   OFFICIAL_WORKERS continuous mode: dataloader workers for the official stream (6)
#   SAVE_TRAINING_STATE  continuous mode: write train_state_step<N>.pt at every save point (1)
#   PROFILE          continuous mode: log per-segment step timings (1; engineering only)
#   AEFD_WARMUP      steps over which λ ramps from 0 to its calibrated value (0 = no ramp); the
#                    only knob that makes the distillation term follow the student instead of
#                    anchoring it to the initialisation from step 0
#   TEACHER          checkpoint (distil towards the frozen --init, the published formulation) or
#                    ema (distil towards a moving average of the student, which is the only way a
#                    run from a checkpoint that cannot act can distil at all); default checkpoint
#   TEACHER_EMA_DEVICE cpu (the fp32 average lives in host RAM and is streamed in, so it costs no
#                    GPU memory) or cuda (resident, 12-14 GB); default cpu
#   TEACHER_EMA_EVERY  student steps folded per average update when offloaded (decay is raised to
#                    the same power, so the time constant is unchanged); default 20
#   TEACHER_EMA_DTYPE fp32 (14.4 GB shadow at 3.6b) or fp16 (half; 2**-11 still resolves a 1e-3 update)
#   TEACHER_EMA_DECAY decay of that average, default --ema
#   RUN_TAG          suffix for the output directories, e.g. `_base` -> runs/aefd_base and
#                    runs/calib_aefd_base; empty keeps the plain names. Set it whenever the same
#                    recipe runs from a different checkpoint, so the two do not overwrite each other
#   DISCRETE_STATE   1 to put the state in the prompt, 0 to leave it out, unset to follow the entry
#   PYTHON           interpreter with torch and this package (default python)
#   GPUS             processes to start (default: every visible card)
#
# BATCH, ACCUM, STEPS, LR, MIN_LR, WARMUP, CLEAN_FM_PROB, ONLINE_AUG_PROB, GRAD_CHECKPOINT,
# LOG_EVERY, SAVE_EVERY and CALIBRATE_STEPS override the recipe's defaults; the defaults are the
# 8xA100-80GB recipe (batch 64 x 1, --no-grad-checkpoint: <=63.5 GiB peak across all four arms).
# continuous_ema overrides these with its own contract defaults (see the block below).
set -euo pipefail

MODE=${1:?mode: calibrate | aefd | frozen_fm | direct_vel | full_fm | continuous_ema}
shift
case "$MODE" in
    calibrate) ARM=${1:?which gradients: aefd | direct_vel}; shift ;;
    continuous_ema | aefd | frozen_fm | direct_vel | full_fm) ;;
    *) echo "ERROR: unknown training mode '$MODE'" >&2; exit 2 ;;
esac

# The cluster wrapper forwards options it does not handle. Resolve them here, before
# constructing SHAPE or opening any logs. Explicit CLI values override environment defaults.
seen_options=" "
while [ "$#" -gt 0 ]; do
    option=${1%%=*}
    case "$option" in
        --seed | --tag) ;;
        --sd-target-share)
            [ "$MODE" = continuous_ema ] || { echo "ERROR: $option requires continuous_ema" >&2; exit 2; } ;;
        *) echo "ERROR: unexpected argument '$1' for $MODE" >&2; exit 2 ;;
    esac
    if [[ $seen_options == *" $option "* ]]; then
        echo "ERROR: duplicate option $option" >&2
        exit 2
    fi
    seen_options+="$option "
    if [[ $1 == *=* ]]; then
        value=${1#*=}
    else
        shift
        value=${1-}
    fi
    if [[ -z $value || $value == --* ]]; then
        echo "ERROR: missing value for $option" >&2
        exit 2
    fi
    case "$option" in
        --seed) SEED=$value ;;
        --tag) RUN_TAG=$value ;;
        --sd-target-share) SD_TARGET_SHARE=$value ;;
    esac
    shift
done
SEED=${SEED-42}
[[ $SEED =~ ^[0-9]+$ ]] || { echo "ERROR: invalid training seed '$SEED'" >&2; exit 2; }
SUFFIX=${RUN_TAG:-}
[[ $SUFFIX != */* ]] || { echo "ERROR: RUN_TAG must be a directory suffix" >&2; exit 2; }
CALIB_SUFFIX=${CALIB_TAG:-$SUFFIX}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")

# continuous_ema is one recipe with two streams, not the generic 8xA100 recipe. Its defaults are
# the contract's (30k steps, 10k official warmup, effective batch 256, 5e-5 -> 3e-5, saves at
# 10k/20k); an explicit environment value still wins. Without these the mode could silently run a
# different experiment (for example the generic accum=1, which makes the calibrated batch 64).
if [ "$MODE" = continuous_ema ]; then
    export ACCUM=${ACCUM:-4}
    export BATCH=${BATCH:-64}
    export TASK_WARMUP=${TASK_WARMUP:-10000}
    export LR=${LR:-5e-5}
    export MIN_LR=${MIN_LR:-3e-5}
    export WARMUP=${WARMUP:-1000}
    export SAVE_EVERY=${SAVE_EVERY:-10000}
    export GRAD_CHECKPOINT=${GRAD_CHECKPOINT:-1}
    export CLEAN_FM_PROB=${CLEAN_FM_PROB:-0}
    export AEFD_WARMUP=${AEFD_WARMUP:-0}
    export TEACHER=${TEACHER:-ema}
    export TEACHER_EMA_DTYPE=${TEACHER_EMA_DTYPE:-fp32}
    export TEACHER_EMA_EVERY=${TEACHER_EMA_EVERY:-1}
    : "${OFFICIAL_DATA:?continuous_ema needs OFFICIAL_DATA (the official LIBERO suites)}"
    [ -d "$OFFICIAL_DATA" ] || { echo "ERROR: OFFICIAL_DATA is not a directory: $OFFICIAL_DATA" >&2; exit 2; }
    : "${ECSD_PARAPHRASES:?continuous_ema needs the reviewed paraphrase bank in ECSD_PARAPHRASES}"
    [ -f "$ECSD_PARAPHRASES" ] || { echo "ERROR: paraphrase bank missing: $ECSD_PARAPHRASES" >&2; exit 2; }
    case "${SD_TARGET_SHARE-0.2}" in
        0|0.0) SD_TARGET_SHARE=0; OBJECTIVE=fm_only ;;
        0.2|0.20) SD_TARGET_SHARE=0.2; OBJECTIVE=aefd ;;
        *) echo "ERROR: expected SD_TARGET_SHARE=0 (FM) or 0.2 (SD), got '$SD_TARGET_SHARE'" >&2; exit 2 ;;
    esac
    OUT="$REPO/runs/$MODE$SUFFIX"
    if [[ -e "$OUT/args.json" || -e "$OUT/metrics.jsonl" || -e "$OUT/grad_share_step$TASK_WARMUP.json" ||
          -d "$OUT/final" || -d "$OUT/final_ema" ]]; then
        echo "ERROR: existing continuous run at $OUT. Choose a fresh --tag or RUN_TAG." >&2
        exit 2
    fi
    echo "continuous_ema objective=$OBJECTIVE sd_target_share=$SD_TARGET_SHARE seed=$SEED out=$OUT" >&2
fi
PYTHON=${PYTHON:-python}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)}
GPUS=${GPUS:-1}
PORT=${MASTER_PORT:-29531}

: "${ECSD_INIT:?set ECSD_INIT to the pi05_libero_jax2pt PyTorch checkpoint directory}"
: "${ECSD_NORM_STATS:?set ECSD_NORM_STATS to the LIBERO norm_stats.json}"
: "${ECSD_PAIRS:?set ECSD_PAIRS to the same-state pair cache}"
[ -f "$ECSD_INIT/model.safetensors" ] || { echo "ERROR: $ECSD_INIT/model.safetensors is missing" >&2; exit 2; }
[ -f "$ECSD_NORM_STATS" ] || { echo "ERROR: $ECSD_NORM_STATS is missing" >&2; exit 2; }
[ -d "$ECSD_PAIRS" ] || { echo "ERROR: $ECSD_PAIRS is missing" >&2; exit 2; }

# Separate concurrent builds by recipe, calibration arm and resolved tag.
export ECSD_CACHE=${ECSD_CACHE:-$REPO/runs/.cache/run-$MODE${ARM:+-$ARM}$SUFFIX}
export PYTHONPATH=$REPO:$REPO/third_party/openpi/src:${PYTHONPATH:-}
mkdir -p "$ECSD_CACHE"

# Which parameters train. `aefd` and `frozen_fm` freeze the action expert; the other two are the
# end-to-end comparators that let it move.
expert_flags() {
    case "$1" in
        aefd | frozen_fm) echo --freeze-expert ;;
        direct_vel | full_fm | continuous_ema) echo --no-freeze-expert ;;
        *)
            echo "ERROR: pick a distilling arm (aefd, direct_vel) or an FM arm (frozen_fm, full_fm), got '$1'" >&2
            exit 2
            ;;
    esac
}

# The caches are per rank (see scripts/rank_cache_env.py) and this directory is where they live.
launch() {
    local cmd=("$PYTHON" -m torch.distributed.run --rdzv-backend c10d
        --rdzv-endpoint "127.0.0.1:$PORT" --nproc-per-node "$GPUS"
        "$HERE/rank_cache_env.py" "$@")
    if [[ ${ECSD_CLUSTER_LOG:-0} == 1 ]]; then
        local log_dir="$REPO/runs/$MODE$SUFFIX"
        mkdir -p "$log_dir"
        "${cmd[@]}" 2>&1 | tee "$log_dir/console.log"
    else
        "${cmd[@]}"
    fi
}

SHAPE=(
    --norm-stats "$ECSD_NORM_STATS"
    --data "$ECSD_PAIRS"
    --batch "${BATCH:-64}"
    --accum "${ACCUM:-1}"
    --action-horizon 10
    --seed "$SEED"
    --lr "${LR:-1e-5}"
    --min-lr "${MIN_LR:-1e-6}"
    --warmup "${WARMUP:-500}"
    --clip 1.0
    --clean-fm-prob "${CLEAN_FM_PROB:-0.3}"
    --online-aug-prob "${ONLINE_AUG_PROB:-0.6}"
    --aefd-warmup "${AEFD_WARMUP:-0}"
    --task-warmup "${TASK_WARMUP:-0}"
    --sd-ramp "${SD_RAMP:-2000}"
    --sd-stop-step "${SD_STOP_STEP:-0}"
    --sd-target-share "${SD_TARGET_SHARE:-0.2}"
    --sd-calibrate-batches "${SD_CALIBRATE_STEPS:-50}"
    --official-workers "${OFFICIAL_WORKERS:-6}"
    --teacher "${TEACHER:-checkpoint}"
    --teacher-ema-dtype "${TEACHER_EMA_DTYPE:-fp32}"
    --teacher-ema-device "${TEACHER_EMA_DEVICE:-cpu}"
    --teacher-ema-every "${TEACHER_EMA_EVERY:-$([ "$MODE" = continuous_ema ] && echo 1 || echo 20)}"
    --log-every "${LOG_EVERY:-20}"
    --save-every "${SAVE_EVERY:-0}"
)
case "${GRAD_CHECKPOINT:-0}" in
    1 | true | True) SHAPE+=(--grad-checkpoint) ;;
    0 | false | False) SHAPE+=(--no-grad-checkpoint) ;;
    *)
        echo "ERROR: GRAD_CHECKPOINT must be 0 or 1, got '$GRAD_CHECKPOINT'" >&2
        exit 2
        ;;
esac

PARAPHRASE_ARGS=()
[ -n "${ECSD_PARAPHRASES:-}" ] && PARAPHRASE_ARGS=(--paraphrase-file "$ECSD_PARAPHRASES")

STATE_ARGS=()
case "${DISCRETE_STATE:-}" in
    1 | true | True) STATE_ARGS=(--discrete-state) ;;
    0 | false | False) STATE_ARGS=(--no-discrete-state) ;;
    "") ;;
    *)
        echo "ERROR: DISCRETE_STATE must be 0, 1 or unset, got '$DISCRETE_STATE'" >&2
        exit 2
        ;;
esac

case "$MODE" in
    calibrate)
        # 50 steps, no optimiser step and no EMA movement; writes runs/calib_<arm>/grad_share.json
        read -ra EXPERT <<< "$(expert_flags "$ARM")"
        launch --init "$ECSD_INIT" "${SHAPE[@]}" "${PARAPHRASE_ARGS[@]}" "${EXPERT[@]}" \
            --out "$REPO/runs/calib_$ARM$SUFFIX" --calibrate-grad-share "${CALIBRATE_STEPS:-50}" "${STATE_ARGS[@]}"
        ;;
    continuous_ema)
        # one process, two data streams, lambda measured at the phase boundary; the expert trains in
        # both phases, so the paired modes' arm flags do not apply here.
        # Optionals are built as arrays: this host's bash aborts on `${X:+--flag "$X"}` under `set -u`
        # when X is unset, which killed a finished 200-step validation at its last line.
        CONTINUOUS_ARGS=(--official-data "$OFFICIAL_DATA")
        [ -n "${TEACHER_EMA_DECAY:-}" ] && CONTINUOUS_ARGS+=(--teacher-ema-decay "$TEACHER_EMA_DECAY")
        # truthiness, not non-emptiness: SAVE_TRAINING_STATE=0 and PROFILE=0 used to enable the flag
        case "${SAVE_TRAINING_STATE:-0}" in
            1 | true | True) CONTINUOUS_ARGS+=(--save-training-state) ;;
        esac
        case "${PROFILE:-0}" in
            1 | true | True) CONTINUOUS_ARGS+=(--profile) ;;
        esac
        launch --init "$ECSD_INIT" "${SHAPE[@]}" "${PARAPHRASE_ARGS[@]}" --no-freeze-expert \
            --out "$OUT" --steps "${STEPS:-30000}" "${STATE_ARGS[@]}" \
            --aefd-weight 0 "${CONTINUOUS_ARGS[@]+"${CONTINUOUS_ARGS[@]}"}"
        ;;
    aefd | frozen_fm | direct_vel | full_fm)
        read -ra EXPERT <<< "$(expert_flags "$MODE")"
        DECAY_ARGS=()
        [ -n "${TEACHER_EMA_DECAY:-}" ] && DECAY_ARGS+=(--teacher-ema-decay "$TEACHER_EMA_DECAY")
        case "$MODE" in
            aefd | direct_vel)
                REPORT=$REPO/runs/calib_$MODE$CALIB_SUFFIX/grad_share.json
                [ -f "$REPORT" ] || {
                    echo "ERROR: $REPORT is missing; run 'train.sh calibrate $MODE' first" >&2
                    exit 2
                }
                OBJECTIVE_ARGS=(--aefd-calibration "$REPORT")
                ;;
            *) OBJECTIVE_ARGS=(--aefd-weight 0) ;;
        esac
        launch --init "$ECSD_INIT" "${SHAPE[@]}" "${PARAPHRASE_ARGS[@]}" "${EXPERT[@]}" \
            --out "$REPO/runs/$MODE$SUFFIX" --steps "${STEPS:-10000}" "${STATE_ARGS[@]}" \
            "${OBJECTIVE_ARGS[@]}" "${DECAY_ARGS[@]+"${DECAY_ARGS[@]}"}"
        ;;
esac
