#!/usr/bin/env bash
# pi0.5 + paired-flow self-distillation on LIBERO.  Method: docs/PAIRED_FLOW_SD.md
#
#   bash scripts/cluster_train_pi05_pfsd.sh calibrate   # 200 steps at weight 0
#   bash scripts/cluster_train_pi05_pfsd.sh run         # the real run (needs SD_WEIGHT)
#
# `calibrate` measures `distill_grad_ratio` = ||d SD / d W_out|| / ||d FM / d W_out||
# at weight 1. The weight that gives the consistency term a `target` share of the FM
# gradient is
#
#       SD_WEIGHT = target / distill_grad_ratio          (target ~ 0.1-0.2)
#
# not `target * ratio`. Read the last `calib N/N` line of the calibrate job log:
#
#   [pfsd] calib 200/200 distill_grad_ratio=0.0177 -> weight=0.0 (weight for a 15% share = 8.4865)
#
# Measured on 1xA6000, batch 1, VLM frozen: ratio 0.018-0.022. Re-measure on the real
# 8-GPU setup with the VLM unfrozen -- a frozen backbone removes most of the gradient
# paths, so the number will move.
#
# Arms (identical init, data and sample budget):
#   SD_WEIGHT=0        paired FM only          <- the ablation the method has to beat
#   SD_WEIGHT=<calib>  paired FM + one-sided SD
#
# Everything else is forwarded to scripts/cluster_train_pi05.sh, which owns the pod
# preparation and then calls scripts/train_pi05_ecsd.sh.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODE=${1:-run}
shift || true

export CONFIG=${CONFIG:-${REPO}/configs/libero_pi05_paired_flow_sd.yaml}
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
    if [ -z "${SD_WEIGHT:-}" ]; then
        echo "SD_WEIGHT is unset. Run \`$0 calibrate\` first and set" >&2
        echo "  SD_WEIGHT = target / distill_grad_ratio" >&2
        echo "Use SD_WEIGHT=0 for the paired-FM control arm." >&2
        exit 1
    fi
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
    echo "usage: $0 {calibrate|run}" >&2
    exit 2
    ;;
esac

echo "paired_flow_sd ${MODE}: ${NUM_GPUS} gpus x batch ${BATCH} = $((NUM_GPUS * BATCH)) global," \
     "${MAX_STEPS} steps, SD_WEIGHT=${SD_WEIGHT}, run_id ${RUN_ID}" >&2

exec bash "${REPO}/scripts/cluster_train_pi05.sh" \
    --config "${CONFIG}" \
    --gpus "${NUM_GPUS}" \
    --batch "${BATCH}" \
    --steps "${MAX_STEPS}" \
    --save-interval "${SAVE_INTERVAL}" \
    --run-id "${RUN_ID}" \
    "$@"
