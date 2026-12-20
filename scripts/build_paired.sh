#!/usr/bin/env bash
# Build the strict paired cache on one node: one rank per GPU, then merge the reports.
#
#   bash scripts/build_paired.sh                  # all suites into $DATA_ROOT/pairs_fixed_v2
#   VERSION=v3 bash scripts/build_paired.sh       # v3 into $DATA_ROOT/pairs_camera_v3_min10
#   VERSION=v3 GPUS=1 SUITES=libero_goal LIMIT_TASKS=1 LIMIT_DEMOS=1 \
#     PAIRS_OUT="$DATA_ROOT/pairs_camera_v3_sample" bash scripts/build_paired.sh
#
# Env: DATA_ROOT (LIBERO data root with hdf5/, plus the LeRobot suites for v2),
#      VERSION (v2 default, or v3 when PAIRS_OUT contains pairs_camera_v3),
#      PAIRS_OUT, MIN_TARGET_PIXELS (v3 default 10, original v3 used 1),
#      LIBERO_HOME, LIBC_ENV (glvnd libEGL prefix), PYTHON, GPUS, SUITES,
#      LIMIT_TASKS, LIMIT_DEMOS (v3), SEED, SPLIT_SEED, DEV_FRACTION, PARAPHRASE_FILE.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")

INHERITED_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
if [ -f "$REPO/.env" ]; then set -a; . "$REPO/.env"; set +a; fi
# A fresh cluster pod ships only the driver's libEGL_nvidia.so.0: the glvnd libEGL and
# vendor directory live in the shared NFS environment (same setup as scripts/build_pairs.sh).
LIBC_ENV=${LIBC_ENV:-${MAGICK_HOME:-/nfs/ofs-llm-ssd/user/shengrenren_i/envs/bin}}

: "${DATA_ROOT:?set DATA_ROOT to the LIBERO data root containing hdf5/}"
: "${LIBERO_HOME:?set LIBERO_HOME to a LIBERO checkout}"
VERSION=${VERSION:-}
if [ -z "$VERSION" ]; then
    case "${PAIRS_OUT:-}" in
        *pairs_camera_v3*) VERSION=v3 ;;
        *) VERSION=v2 ;;
    esac
fi
case "$VERSION" in
    v2|v3) ;;
    *) echo "VERSION must be v2 or v3, got $VERSION" >&2; exit 1 ;;
esac
LIMIT_TASKS=${LIMIT_TASKS:-0}
LIMIT_DEMOS=${LIMIT_DEMOS:-0}
MIN_TARGET_PIXELS=${MIN_TARGET_PIXELS:-10}
if [ "$VERSION" = v3 ] && ! [[ $MIN_TARGET_PIXELS =~ ^[1-9][0-9]*$ ]]; then
    echo "MIN_TARGET_PIXELS must be a positive integer" >&2
    exit 1
fi
if [ -z "${PAIRS_OUT:-}" ]; then
    if [ "$VERSION" = v3 ]; then
        PAIRS_OUT="$DATA_ROOT/pairs_camera_v3"
        if [ "$MIN_TARGET_PIXELS" != 1 ]; then PAIRS_OUT="${PAIRS_OUT}_min${MIN_TARGET_PIXELS}"; fi
        if [ "$LIMIT_TASKS" -gt 0 ] || [ "$LIMIT_DEMOS" -gt 0 ]; then PAIRS_OUT="${PAIRS_OUT}_sample"; fi
    else
        PAIRS_OUT="$DATA_ROOT/pairs_fixed_v2"
    fi
fi
PYTHON=${PYTHON:-$REPO/.venv/bin/python}
DEVICES=${DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)}
DEVICES=${DEVICES:-1}
GPUS=${GPUS:-$DEVICES}
SUITES=${SUITES:-}
if [ -z "${SEED:-}" ]; then
    if [ "$VERSION" = v3 ]; then SEED=42; else SEED=0; fi
fi
SPLIT_SEED=${SPLIT_SEED:-0}
DEV_FRACTION=${DEV_FRACTION:-0.1}
if [ "$GPUS" -lt 1 ] || [ "$DEVICES" -lt 1 ]; then
    echo "At least one EGL device is required" >&2
    exit 1
fi
PARAPHRASE_FILE=${PARAPHRASE_FILE:-$REPO/data/paraphrases_libero_v1.json}
LOGS=${LOGS:-$PAIRS_OUT/_logs/$(date '+%Y%m%d-%H%M%S')}

export HOME=${HOME:-/tmp}
if [ -d "$LIBC_ENV/lib" ]; then
    export LD_LIBRARY_PATH="$LIBC_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}${INHERITED_LD_LIBRARY_PATH:+:$INHERITED_LD_LIBRARY_PATH}"
    export __EGL_VENDOR_LIBRARY_DIRS="$LIBC_ENV/share/glvnd/egl_vendor_nvidia.d"
fi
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
    args=(--data-root "$DATA_ROOT" --out "$PAIRS_OUT" --version "$VERSION"
          --rank "$rank" --world "$GPUS" --seed "$SEED" --split-seed "$SPLIT_SEED"
          --dev-fraction "$DEV_FRACTION" --limit-demos "$LIMIT_DEMOS"
          --paraphrase-file "$PARAPHRASE_FILE")
    [ "$VERSION" = v3 ] && args+=(--min-target-pixels "$MIN_TARGET_PIXELS")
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
merge_args=(--data-root "$DATA_ROOT" --out "$PAIRS_OUT" --version "$VERSION" --merge --commit "$COMMIT")
"$PYTHON" -m aefd.data.paired_cache "${merge_args[@]}" 2>&1 | tee "$LOGS/merge.log"
echo "done -> $PAIRS_OUT"
