#!/usr/bin/env bash
# Build the strict paired cache on one node: one rank per GPU, then merge the reports.
#
#   bash scripts/build_paired.sh            # all suites into $DATA_ROOT/pairs_fixed_v2
#   GPUS=2 SUITES=libero_goal bash scripts/build_paired.sh
#
# Env: DATA_ROOT (LIBERO data root with hdf5/ and <suite>_no_noops_1.0.0_lerobot/),
#      PAIRS_OUT (default $DATA_ROOT/pairs_fixed_v2), LIBERO_HOME, PYTHON,
#      GPUS, SUITES, LIMIT_TASKS, SEED, SPLIT_SEED, DEV_FRACTION, PARAPHRASE_FILE.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")

if [ -f "$REPO/.env" ]; then set -a; . "$REPO/.env"; set +a; fi

: "${DATA_ROOT:?set DATA_ROOT to the LIBERO data root containing hdf5/ and the LeRobot suites}"
: "${LIBERO_HOME:?set LIBERO_HOME to a LIBERO checkout}"
PAIRS_OUT=${PAIRS_OUT:-$DATA_ROOT/pairs_fixed_v2}
PYTHON=${PYTHON:-$REPO/.venv/bin/python}
DEVICES=${DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)}
DEVICES=${DEVICES:-1}
GPUS=${GPUS:-$DEVICES}
SUITES=${SUITES:-}
LIMIT_TASKS=${LIMIT_TASKS:-0}
SEED=${SEED:-0}
SPLIT_SEED=${SPLIT_SEED:-0}
DEV_FRACTION=${DEV_FRACTION:-0.1}
if [ "$GPUS" -lt 1 ] || [ "$DEVICES" -lt 1 ]; then
    echo "At least one EGL device is required" >&2
    exit 1
fi
PARAPHRASE_FILE=${PARAPHRASE_FILE:-$REPO/data/paraphrases_libero_v1.json}
LOGS=${LOGS:-$PAIRS_OUT/_logs/$(date '+%Y%m%d-%H%M%S')}

export HOME=${HOME:-/tmp}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="$REPO:$LIBERO_HOME:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export LIBERO_HOME
LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$PAIRS_OUT/_libero_config}
export LIBERO_CONFIG_PATH
if [ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ]; then
    inner="$LIBERO_HOME/libero/libero"
    mkdir -p "$LIBERO_CONFIG_PATH"
    printf 'benchmark_root: %s\nbddl_files: %s\ninit_states: %s\ndatasets: %s\nassets: %s\n' \
        "$inner" "$inner/bddl_files" "$inner/init_files" "$inner/datasets" "$inner/assets" \
        > "$LIBERO_CONFIG_PATH/config.yaml"
fi

mkdir -p "$LOGS"
COMMIT=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)

pids=()
for rank in $(seq 0 $((GPUS - 1))); do
    args=(--data-root "$DATA_ROOT" --out "$PAIRS_OUT" --rank "$rank" --world "$GPUS"
          --seed "$SEED" --split-seed "$SPLIT_SEED" --dev-fraction "$DEV_FRACTION"
          --paraphrase-file "$PARAPHRASE_FILE")
    [ -n "$SUITES" ] && args+=(--suites $SUITES)
    [ "$LIMIT_TASKS" -gt 0 ] && args+=(--limit-tasks "$LIMIT_TASKS")
    MUJOCO_EGL_DEVICE_ID=$((rank % DEVICES)) "$PYTHON" -m aefd.data.paired_cache "${args[@]}" \
        > "$LOGS/rank${rank}.log" 2>&1 &
    pids+=($!)
    echo "started rank $rank (pid ${pids[-1]}, EGL device $((rank % DEVICES))) -> $LOGS/rank${rank}.log"
done

failed=0
for rank in $(seq 0 $((GPUS - 1))); do
    if ! wait "${pids[$rank]}"; then
        echo "rank $rank FAILED; tail of its log:" >&2
        tail -n 20 "$LOGS/rank${rank}.log" >&2
        failed=$((failed + 1))
    fi
done

[ "$failed" -eq 0 ] || { echo "$failed rank(s) failed" >&2; exit 1; }
merge_args=(--data-root "$DATA_ROOT" --out "$PAIRS_OUT" --merge --commit "$COMMIT")
"$PYTHON" -m aefd.data.paired_cache "${merge_args[@]}" 2>&1 | tee "$LOGS/merge.log"
echo "done -> $PAIRS_OUT"
