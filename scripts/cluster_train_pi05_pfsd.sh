#!/usr/bin/env bash
# pi0.5 + paired-flow self-distillation on LIBERO.  Method: docs/PAIRED_FLOW_SD.md
#
#   bash scripts/cluster_train_pi05_pfsd.sh calibrate
#   bash scripts/cluster_train_pi05_pfsd.sh run --sd-weight 1.0 --run-id pfsd_w1.0
#   bash scripts/cluster_train_pi05_pfsd.sh run --sd-weight 0   --run-id pfsd_w0
#
# Arguments are flags, not environment variables: the arm being launched is the thing
# under test, so it belongs on the command line where it lands in the job log and in
# `ps`, not in an inherited shell variable that can silently differ from what the
# operator thinks they set.
#
# `calibrate` measures `distill_grad_ratio` = ||d SD / d W_out|| / ||d FM / d W_out||
# at weight 1. The weight that gives the consistency term a `target` share of the FM
# gradient is
#
#       sd_weight = target / distill_grad_ratio          (target ~ 0.1-0.2)
#
# not `target * ratio`. The probe logs the value it implies, so the number does not
# have to be recomputed by hand:
#
#   [pfsd] calib 200/200 distill_grad_ratio=0.1482 -> weight=0.0 (weight for a 15% share = 1.0121)
#
# Measured on 8xH800, batch 4, VLM unfrozen, language axis live: ratio 0.1482 (p25
# 0.0822, p75 0.2618) -> 1.0 for a 15% share. A frozen backbone removes most of the
# gradient paths and gives 0.018-0.022 on one A6000, which is not this configuration;
# re-measure whenever the perturbation mix or the frozen-module set changes.
#
# Arms (identical init, data and sample budget):
#   --sd-weight 0      paired FM only          <- the ablation the method has to beat
#   --sd-weight 1.0    paired FM + one-sided SD
#
# Everything else is forwarded to scripts/cluster_train_pi05.sh, which owns the pod
# preparation and then calls scripts/train_pi05_ecsd.sh.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

usage() {
    cat >&2 <<'EOF'
usage: cluster_train_pi05_pfsd.sh {calibrate|run} [options] [-- extra args]

  calibrate    200 steps at weight 0. Measures `distill_grad_ratio` and prints the
               weight that gives the consistency term a 15% share of the FM gradient.
  run          The real run. --sd-weight is required; 0 is the paired-FM control arm.

options:
  --sd-weight FLOAT   consistency-term weight. 0 = paired FM only (the ablation arm)
  --run-id STR        default: pfsd_w<weight>. Must be a new id: `trainer.is_resume:
                      true` turns a repeat of an existing one into a silent no-op
  --gpus N            default 8
  --batch N           per-device batch, default 4 (8 x 4 x 30000 = 0.96M samples)
  --max-steps N       default 200 (calibrate) / 30000 (run)
  --save-interval N   default 1000 (calibrate) / 10000 (run)
  --config PATH       default configs/libero_pi05_paired_flow_sd.yaml
  --state-share F     fraction of each batch replaced by a generated episode from a
                      perturbed physical state (default 0 = off). Each rank runs the
                      simulators itself, so this needs EGL in the training pod.
  --state-mix SPEC    default robot_init:1.0,object_layout:0.0. object_layout produces
                      nothing above ~1 cm until the per-phase retarget exists
  --state-tasks N     tasks per suite to generate from (default 2, 0 = every task)
  --state-max-tasks N hard cap on simulator threads per rank (default 8)
  --state-resolution N  render size for generated frames (default 224)
  --state-statistics P  dataset_statistics.json for the normalization. Default: the
                      run directory's own if it exists, else a clear error
  --state-render SPEC   Level-2 categories to re-render on generated episodes:
                      camera,lighting,background (default all three), or 'none'
  --state-cache DIR   read episodes produced offline by tools/generate_episodes.py
                      instead of running simulators inside training. No EGL, no producer
                      threads, ~1.3 ms per substituted sample.
  --state-variants N  independent re-renders carried per accepted episode (default 2).
                      One accepted episode serves ~100 samples, so 1 variant would give the
                      camera axis very few distinct draws; each costs ~440 ms and ~29 MiB'
  --state-yield-check run tools/check_level1_yield.py with the same task selection
                      first and abort if no task produced a successful episode
  -h, --help          this text
  --                  everything after is forwarded to cluster_train_pi05.sh,
                      e.g. --dry-run
EOF
}

MODE=""
SD_WEIGHT="${SD_WEIGHT-}"
RUN_ID="${RUN_ID-}"
NUM_GPUS="${NUM_GPUS-}"
BATCH="${BATCH-}"
MAX_STEPS="${MAX_STEPS-}"
SAVE_INTERVAL="${SAVE_INTERVAL-}"
CONFIG="${CONFIG-}"
STATE_SHARE="${STATE_SHARE-0.0}"
STATE_MIX="${STATE_MIX-robot_init:1.0,object_layout:0.0}"
STATE_TASKS="${STATE_TASKS-2}"
STATE_MAX_TASKS="${STATE_MAX_TASKS-8}"
STATE_RESOLUTION="${STATE_RESOLUTION-224}"
STATE_STATISTICS="${STATE_STATISTICS-}"
STATE_RENDER="${STATE_RENDER-camera,lighting,background}"
STATE_VARIANTS="${STATE_VARIANTS-2}"
STATE_CACHE="${STATE_CACHE-}"
STATE_YIELD_CHECK="${STATE_YIELD_CHECK-0}"
EXTRA=()

# A bare first argument is still accepted as the mode, so `... calibrate` keeps working.
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
    MODE="$1"
    shift
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --mode)          MODE="$2"; shift 2 ;;
        --sd-weight)     SD_WEIGHT="$2"; shift 2 ;;
        --run-id)        RUN_ID="$2"; shift 2 ;;
        --gpus)          NUM_GPUS="$2"; shift 2 ;;
        --batch)         BATCH="$2"; shift 2 ;;
        --max-steps)     MAX_STEPS="$2"; shift 2 ;;
        --save-interval) SAVE_INTERVAL="$2"; shift 2 ;;
        --config)        CONFIG="$2"; shift 2 ;;
        --state-share)   STATE_SHARE="$2"; shift 2 ;;
        --state-mix)     STATE_MIX="$2"; shift 2 ;;
        --state-tasks)   STATE_TASKS="$2"; shift 2 ;;
        --state-max-tasks) STATE_MAX_TASKS="$2"; shift 2 ;;
        --state-resolution) STATE_RESOLUTION="$2"; shift 2 ;;
        --state-statistics) STATE_STATISTICS="$2"; shift 2 ;;
        --state-render)  STATE_RENDER="$2"; shift 2 ;;
        --state-variants) STATE_VARIANTS="$2"; shift 2 ;;
        --state-cache)   STATE_CACHE="$2"; shift 2 ;;
        --state-yield-check) STATE_YIELD_CHECK=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        --)              shift; EXTRA+=("$@"); break ;;
        *)               EXTRA+=("$1"); shift ;;
    esac
done

MODE="${MODE:-run}"

export CONFIG="${CONFIG:-${REPO}/configs/libero_pi05_paired_flow_sd.yaml}"
export VARIANT=paired_flow_sd
# No EMA teacher on this path, so nothing to freeze out of the optimizer.
export FREEZE_MODULES=${FREEZE_MODULES-}

case "${MODE}" in
  calibrate)
    # weight 0 keeps the SD term out of the total loss while the probe still measures
    # it: the gradient ratio is a property of the two terms, not of the weight.
    export SD_WEIGHT=0.0
    export NUM_GPUS=${NUM_GPUS:-8}
    export BATCH=${BATCH:-4}
    export MAX_STEPS=${MAX_STEPS:-200}
    export SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
    # Timestamped: `trainer.is_resume: true` turns a repeat of the same run_id into a
    # silent no-op (the loop never runs, the job exits 0, the log says nothing).
    export RUN_ID=${RUN_ID:-calib_pfsd_$(date +%m%d_%H%M)}
    ;;
  run)
    if [ -z "${SD_WEIGHT}" ]; then
        echo "--sd-weight is required for 'run'. Calibrate first, then pass" >&2
        echo "  --sd-weight = 0.15 / distill_grad_ratio" >&2
        echo "Use --sd-weight 0 for the paired-FM control arm." >&2
        exit 1
    fi
    export SD_WEIGHT
    export NUM_GPUS=${NUM_GPUS:-8}
    export BATCH=${BATCH:-4}
    # Sample budget, not step count, is what has to match across arms:
    # 8 x 4 x 30000 = 0.96M distinct samples, the same as the 30k ECSD runs. The joint
    # batch doubles activations per step but not the number of distinct samples, so
    # this number does not need to be halved.
    export MAX_STEPS=${MAX_STEPS:-30000}
    export SAVE_INTERVAL=${SAVE_INTERVAL:-10000}
    export RUN_ID=${RUN_ID:-pfsd_w${SD_WEIGHT}}
    ;;
  *)
    echo "unknown mode '${MODE}'" >&2
    usage
    exit 2
    ;;
esac

echo "paired_flow_sd ${MODE}: ${NUM_GPUS} gpus x batch ${BATCH} = $((NUM_GPUS * BATCH)) global," \
     "${MAX_STEPS} steps, sd_weight=${SD_WEIGHT}, run_id ${RUN_ID}" >&2

# ---- Level-1 physical-state expansion (share 0 = the arm is exactly the old one) ----
export STATE_SHARE STATE_MIX STATE_TASKS STATE_MAX_TASKS STATE_RESOLUTION STATE_RENDER STATE_VARIANTS
export STATE_CACHE
export STATE_STATISTICS
if awk "BEGIN{exit !(${STATE_SHARE} > 0)}"; then
    if ! awk "BEGIN{exit !(${STATE_SHARE} <= 1)}"; then
        echo "--state-share must be in (0, 1], got ${STATE_SHARE}" >&2
        exit 2
    fi
    # The generated sample needs the dataset's own normalization, which the trainer writes
    # into the run directory. A resumed run can use its own copy; a fresh one cannot have
    # it yet, so it has to be pointed at an existing run's statistics explicitly.
    if [ -z "${STATE_STATISTICS}" ]; then
        CANDIDATE="${RUN_ROOT_DIR:-${REPO}/playground/Checkpoints}/${RUN_ID}/dataset_statistics.json"
        if [ -f "${CANDIDATE}" ]; then
            STATE_STATISTICS="${CANDIDATE}"
        else
            echo "--state-share ${STATE_SHARE} needs --state-statistics: a fresh run has no" >&2
            echo "dataset_statistics.json yet, and generated actions must be expressed in that" >&2
            echo "space. Point it at an existing run's file, e.g." >&2
            echo "  --state-statistics \${RUN_ROOT_DIR}/pfsd_w1.0/dataset_statistics.json" >&2
            exit 2
        fi
    fi
    export STATE_STATISTICS
    echo "physical_state: share=${STATE_SHARE}, mix=${STATE_MIX}, tasks_per_suite=${STATE_TASKS}" \
         "(cap ${STATE_MAX_TASKS}/rank), render=${STATE_RENDER}, stats=${STATE_STATISTICS}" \
         "cache=${STATE_CACHE:-<online>}" >&2
    if [ -n "${STATE_CACHE}" ] && [ ! -d "${STATE_CACHE}" ]; then
        echo "--state-cache ${STATE_CACHE} does not exist; build it with" >&2
        echo "  python tools/generate_episodes.py --out ${STATE_CACHE} --data-mix openpi_libero_all" >&2
        exit 2
    fi
    if [ "${STATE_YIELD_CHECK}" = "1" ]; then
        # A pool that cannot produce does not fail; it silently leaves the share unfilled.
        # Refuse to launch a share that no task can actually fill.
        echo "preflight: tools/check_level1_yield.py (1 variant per task)" >&2
        LIBERO_HOME="${LIBERO_HOME:-/nfs/ofs-llm-ssd/user/shengrenren_i/research/LIBERO}"
        (
            cd "${REPO}" && \
            LIBERO_HOME="${LIBERO_HOME}" \
            DATA_ROOT="${DATA_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}" \
            MUJOCO_GL=egl \
            PYTHONPATH="${LIBERO_HOME}:${REPO}:${PYTHONPATH:-}" \
            .venv/bin/python tools/check_level1_yield.py \
                --data-mix openpi_libero_all \
                --tasks-per-suite "${STATE_TASKS}" \
                --variants 1 --layout-variants 0 --resolution 96
        ) || {
            echo "the yield check produced no successful episode -- refusing to launch" >&2
            exit 3
        }
    fi
else
    export STATE_SHARE=0.0
fi

exec bash "${REPO}/scripts/cluster_train_pi05.sh" \
    --config "${CONFIG}" \
    --gpus "${NUM_GPUS}" \
    --batch "${BATCH}" \
    --steps "${MAX_STEPS}" \
    --save-interval "${SAVE_INTERVAL}" \
    --run-id "${RUN_ID}" \
    ${EXTRA[@]+"${EXTRA[@]}"}
