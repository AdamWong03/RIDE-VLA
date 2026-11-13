#!/usr/bin/env bash
# Minimal end-to-end check of the pipeline: one suite, one initial state, group size 2, 20
# training steps, under its own RUN root so a real run stays clean. Expect a low score (a 20-step
# Stage 0); the point is that prepare_demos -> Stage 0 -> serve -> collect -> eval -> train -> eval
# all run and that the distill rows exist.
#
# Only the number of steps shrinks: the global batch stays the arm's 64, because the batch is a
# hyperparameter. A node that cannot host it cannot run even the smoke -- 64 rows at the default
# amp precision is 8 per rank on eight 80 GB cards (58 GB of optimiser state per rank). On a
# 48 GB card use `TRAIN_EXTRA=--precision\ bf16`, which is the only combination that fits.
#
#   bash scripts/opsd/smoke.sh
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

export RUN=${RUN_SMOKE:-${REPO_ROOT}/runs/opsd_smoke}
export PER_TASK=${PER_TASK:-1}
export STAGE0_STEPS=${STAGE0_STEPS:-20}
export ROUNDS=${ROUNDS:-1}
export ROUND_STEPS=${ROUND_STEPS:-20}
export TRAIN_INIT_IDS=${TRAIN_INIT_IDS:-0-0}
export EVAL_INIT_IDS=${EVAL_INIT_IDS:-0-0}
export GROUP_SIZE=${GROUP_SIZE:-2}
export SUITES=${SUITES:-libero_spatial}
export BATCH=${BATCH:-64}                # the arm's batch; the smoke only shrinks the steps
export TRAIN_EXTRA=${TRAIN_EXTRA:---warmup 5 --log-every 5}
export ARM=${ARM:-opsd}

[ -f "${BASE_CKPT}/model.safetensors" ] || {
    echo "missing ${BASE_CKPT}; run: bash scripts/opsd/setup.sh --convert" >&2
    exit 2
}
bash "${REPO_ROOT}/scripts/opsd/run_pipeline.sh"
