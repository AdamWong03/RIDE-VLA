#!/usr/bin/env bash
# Train the certified self-distillation arms.  Method: docs/CERTIFIED_SD.md
#
#   bash scripts/train_pi05_certified.sh --arm teacher --cache DIR/gen1 --teacher-id gen1 \
#       --statistics RUN/dataset_statistics.json --run-id csd_gen1_teacher
#   bash scripts/train_pi05_certified.sh --arm label   --cache DIR/gen1 --teacher-id gen1 \
#       --statistics RUN/dataset_statistics.json --run-id csd_gen1_label
#
# --arm teacher   v_T on trusted samples, the successful chunk elsewhere
# --arm label     the successful chunk on every rollout sample
#
# Next generation: serve this run's checkpoint as the teacher, generate into a new directory
# with a new --teacher-id, and pass --pretrained <that checkpoint> --teacher-id gen2 here.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ARM=""; CACHE=""; TEACHER_ID=""; STATISTICS=""; RUN_ID=""; CLUSTER=0; SMOKE=0
export CONFIG=${CONFIG:-${REPO}/configs/libero_pi05_certified_sd.yaml}
export NUM_GPUS=${NUM_GPUS:-8} BATCH=${BATCH:-8} MAX_STEPS=${MAX_STEPS:-30000} SAVE_INTERVAL=${SAVE_INTERVAL:-10000}
while [ $# -gt 0 ]; do
    case "$1" in
        --arm) ARM=$2; shift 2 ;;
        --cache) CACHE=$2; shift 2 ;;
        --teacher-id) TEACHER_ID=$2; shift 2 ;;
        --statistics) STATISTICS=$2; shift 2 ;;
        --run-id) RUN_ID=$2; shift 2 ;;
        --pretrained) export PI05_CKPT=$2; shift 2 ;;
        --gpus) NUM_GPUS=$2; shift 2 ;;
        --batch) BATCH=$2; shift 2 ;;
        --max-steps) MAX_STEPS=$2; shift 2 ;;
        --save-interval) SAVE_INTERVAL=$2; shift 2 ;;
        --cluster) CLUSTER=1; shift ;;
        --smoke) SMOKE=1; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
case "${ARM}" in
    teacher) VELOCITY=true;  export FREEZE_MODULES=ecsd_teacher ;;
    label)   VELOCITY=false; export FREEZE_MODULES= ;;
    *) echo "--arm must be 'teacher' or 'label'" >&2; exit 2 ;;
esac
for value in "${CACHE}" "${TEACHER_ID}" "${STATISTICS}" "${RUN_ID}"; do
    [ -n "${value}" ] || { echo "need --cache, --teacher-id, --statistics, --run-id" >&2; exit 2; }
done
[ -d "${CACHE}" ] || { echo "no cache at ${CACHE}; run scripts/generate_certified_cache.sh" >&2; exit 2; }
[ -f "${STATISTICS}" ] || { echo "no statistics file at ${STATISTICS}" >&2; exit 2; }

if [ "${SMOKE}" = "1" ]; then
    # Not the launcher's `smoke` mode: that forces batch 1, and half of one sample rounds to
    # no rollout at all, so the branch under test would never run. Backbone frozen to fit a
    # single card; the teacher forward, the target rule and the checkpoint save still run.
    # Append `_smoke` to the run id: a 20-step run in the same directory as a real one leaves
    # a checkpoint the real run would resume from, and this one is written with frozen
    # modules (no backbone weights) and can be truncated by the teardown.
    RUN_ID=${RUN_ID}_smoke
    NUM_GPUS=1 BATCH=2 MAX_STEPS=20 SAVE_INTERVAL=20
    if [ "${ARM}" = "teacher" ]; then export FREEZE_MODULES=ecsd_teacher,vlm; else export FREEZE_MODULES=vlm; fi
fi

export RUN_ID STATE_CACHE=${CACHE} STATE_STATISTICS=${STATISTICS} STATE_SHARE=0.5 STATE_RENDER=noneexport TRAIN_EXTRA_ARGS="--framework.physical_state.certified.teacher_id ${TEACHER_ID} --framework.physical_state.certified.teacher_velocity ${VELOCITY}"
echo "certified_sd arm=${ARM} teacher=${TEACHER_ID} cache=${CACHE} run=${RUN_ID}: ${NUM_GPUS}x${BATCH}, ${MAX_STEPS} steps" >&2

if [ "${CLUSTER}" = "1" ]; then
    exec bash "${REPO}/scripts/cluster_train_pi05.sh" --config "${CONFIG}" --gpus "${NUM_GPUS}" --batch "${BATCH}" \
        --steps "${MAX_STEPS}" --save-interval "${SAVE_INTERVAL}" --run-id "${RUN_ID}"
fi
exec bash "${REPO}/scripts/train_pi05_ecsd.sh"
