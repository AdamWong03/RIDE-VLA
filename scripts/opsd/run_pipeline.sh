#!/usr/bin/env bash
# The whole experiment for one arm: Stage 0 (shared), then ROUNDS rounds of collect -> train -> eval.
#
#   ARM=opsd bash scripts/opsd/run_pipeline.sh
#   ARM=rft  bash scripts/opsd/run_pipeline.sh      # same Stage 0 and same round-1 rollouts
#
# Arms: sft | rft | opsd | opsd_wrongref | opsd_noref (see opsd/train.py). Every step is
# skipped when its output exists, so rerunning resumes and arms share what they can:
#
#   RUN/demo_episodes.json, RUN/assets, RUN/demos     prepare_demos (once)
#   RUN/round0/sft/final                              Stage 0: few-shot SFT from pi05_base
#   RUN/round0/eval                                   its LIBERO score (the starting point)
#   RUN/round1/rollouts                               rollouts of the Stage 0 policy, shared by every arm
#   RUN/<arm>/round<r>/{rollouts,train,eval}          per-arm rounds (rollouts from round 2 on)
#
# "sft" as an arm continues demo-only training for the same steps: the "just train longer" control.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARM=${ARM:?set ARM=sft|rft|opsd|opsd_wrongref|opsd_noref}
ROUNDS=${ROUNDS:-3}
PER_TASK=${PER_TASK:-1}                 # demos per task (1 -> 40 trajectories, piRL's pi0.5 budget)
STAGE0_STEPS=${STAGE0_STEPS:-5000}
ROUND_STEPS=${ROUND_STEPS:-2000}
BATCH=${BATCH:-64}
GROUP_SIZE=${GROUP_SIZE:-8}
TRAIN_INIT_IDS=${TRAIN_INIT_IDS:-0-9}   # starts used for rollouts: 40 tasks x 10 x GROUP_SIZE 8 = 3200
                                        # episodes/round, ~50 GB (two 224 frames per query)
EVAL_INIT_IDS=${EVAL_INIT_IDS:-0-49}    # the official protocol evaluates all 50
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
cd "${REPO_ROOT}"

evaluate() {  # CKPT OUT
    [ -n "$(ls "$2"/*.jsonl 2>/dev/null)" ] && [ -f "$2/summary.json" ] && return 0
    mkdir -p "$2"
    bash scripts/opsd/with_servers.sh "$1" opsd.collect --eval --suites ${SUITES} --init-ids "${EVAL_INIT_IDS}" \
        --results "$2/results.jsonl"
    "${LIBERO_PY}" -m opsd.summarize "$2" | tee "$2/summary.json"
}

collect() {  # CKPT OUT ROUND
    if [ ! -f "$2/.done" ]; then
        bash scripts/opsd/with_servers.sh "$1" opsd.collect --out "$2" --round "$3" --group-size "${GROUP_SIZE}" \
            --suites ${SUITES} --init-ids "${TRAIN_INIT_IDS}"
        touch "$2/.done"
    fi
    "${LIBERO_PY}" -m opsd.summarize "$2" --groups | tee "$2/summary.json"
}

# ---- Stage 0 (shared by every arm)
if [ ! -f "${RUN}/demo_episodes.json" ]; then
    "${OPENPI_PY}" -m opsd.prepare_demos --out "${RUN}" --per-task "${PER_TASK}" --repo "${DEMO_REPO}"
fi
COMMON=(--norm-stats "${RUN}/assets/physical-intelligence/libero" --demo-selection "${RUN}/demo_episodes.json"
        --batch "${BATCH}")
if [ ! -f "${RUN}/round0/sft/final/model.safetensors" ]; then
    bash scripts/opsd/train.sh --objective sft --init "${BASE_CKPT}" "${COMMON[@]}" --steps "${STAGE0_STEPS}" \
        --warmup 1000 --save-every 1000 --out "${RUN}/round0/sft"
fi
evaluate "${RUN}/round0/sft/final" "${RUN}/round0/eval"
# piRL's few-shot pi0.5 starts at 77.1% (its SFT step count is unpublished). A Stage 0 far from
# that makes every comparison with piRL / pi-StepNFT / Q-VGM start from a different place:
# evaluate RUN/round0/sft/step_* and adjust STAGE0_STEPS before running the rounds.
"${LIBERO_PY}" - "${RUN}/round0/eval/summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
avg = s.get("average_of_suites", 0.0)
print(f"Stage 0 average {avg:.1%} (piRL few-shot SFT: 77.1%)")
if abs(avg - 0.771) > 0.08:
    print("WARNING: Stage 0 is more than 8 points from piRL's starting point; consider adjusting STAGE0_STEPS")
PY

# ---- rounds
prev="${RUN}/round0/sft/final"
for r in $(seq 1 "${ROUNDS}"); do
    if [ "${r}" = 1 ]; then rollouts="${RUN}/round1/rollouts"; else rollouts="${RUN}/${ARM}/round${r}/rollouts"; fi
    out="${RUN}/${ARM}/round${r}"
    if [ "${ARM}" != "sft" ]; then
        collect "${prev}" "${rollouts}" "${r}"
        ROLLOUT_ARGS=(--rollouts "${rollouts}" --library "${RUN}/demos")
    else
        ROLLOUT_ARGS=()
    fi
    if [ ! -f "${out}/train/final/model.safetensors" ]; then
        # shellcheck disable=SC2086
        bash scripts/opsd/train.sh --objective "${ARM}" --init "${prev}" "${COMMON[@]}" \
            ${ROLLOUT_ARGS[@]+"${ROLLOUT_ARGS[@]}"} \
            --steps "${ROUND_STEPS}" --warmup 100 --out "${out}/train" ${TRAIN_EXTRA}
    fi
    evaluate "${out}/train/final" "${out}/eval"
    prev="${out}/train/final"
done
echo "done: ${ARM}; per-round scores in ${RUN}/${ARM}/round*/eval/summary.json"
