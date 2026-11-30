#!/usr/bin/env bash
# Build the whole offline pair cache on one node: one rank per GPU, then merge the reports.
#
#   bash scripts/build_pairs.sh                          # 8 ranks, four suites, into $PAIRS_OUT
#   GPUS=2 SUITES=libero_goal LIMIT_TASKS=1 bash scripts/build_pairs.sh   # smoke
#
# This is the script the cluster job runs, so the paths default to this machine's NFS layout and
# every one of them is an override:
#
#   DATA_ROOT    LIBERO data root: <suite>_no_noops_1.0.0_lerobot/ and hdf5/
#   PAIRS_OUT    pair cache root; training passes it as --data     (default $DATA_ROOT/pairs_v1)
#   LIBERO_HOME  a LIBERO checkout, for `import libero` and the bddl files
#   PYTHON       interpreter with numpy/PIL/mujoco/robosuite/libero
#                (default: the repo's pinned OpenPI venv)
#   LIBC_ENV     a conda prefix carrying libstdc++, libEGL (glvnd) and the EGL vendor json the
#                image lacks (default: the shared micromamba env on NFS)
#   GPUS         ranks to start, one EGL device each (default: every card `nvidia-smi` reports)
#   SUITES       comma-separated short suite names (default: all four)
#   VARIANTS     perturbed branches per frame, K (default 4)
#   SEED         perturbation seed, mixed per task (default 0)
#   LIMIT_TASKS  build at most N tasks per rank (smoke test)
#   LOGS         where each rank's log goes (default: $PAIRS_OUT/_logs/<timestamp>)
#
# A killed job is restartable: `build_pairs.py` skips a task whose episodes are already recorded
# in its part manifest, so resubmitting the same command continues instead of starting over.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")

DATA_ROOT=${DATA_ROOT:-/nfs/ofs-llm-ssd/user/shengrenren_i/data/libero/libero}
PAIRS_OUT=${PAIRS_OUT:-$DATA_ROOT/pairs_v1}
LIBERO_HOME=${LIBERO_HOME:-/nfs/ofs-llm-ssd/user/shengrenren_i/research/LIBERO}
for directory in "$DATA_ROOT" "$LIBERO_HOME"; do
    [ -d "$directory" ] || { echo "ERROR: $directory is not a directory" >&2; exit 2; }
done

PYTHON=${PYTHON:-$REPO/third_party/openpi/.venv/bin/python}
[ -x "$PYTHON" ] || { echo "ERROR: $PYTHON is not executable" >&2; exit 2; }
LIBC_ENV=${LIBC_ENV:-/nfs/ofs-llm-ssd/user/shengrenren_i/envs/bin}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)}
GPUS=${GPUS:-1}
SUITES=${SUITES:-}
VARIANTS=${VARIANTS:-4}
SEED=${SEED:-0}
LIMIT_TASKS=${LIMIT_TASKS:-0}
LOGS=${LOGS:-$PAIRS_OUT/_logs/$(date '+%Y%m%d-%H%M%S')}

# A fresh pod has no writable HOME, no libstdc++ new enough for the venv, no glvnd libEGL and no
# EGL vendor directory; the image ships only the driver's libEGL_nvidia.so.0. Both come from the
# NFS conda prefix, which is why nothing here activates conda.
export HOME=${HOME:-/tmp}
export MAGICK_HOME="$LIBC_ENV"
export LD_LIBRARY_PATH="$LIBC_ENV/lib:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_DIRS="$LIBC_ENV/share/glvnd/egl_vendor_nvidia.d"
export PYTHONPATH="$REPO:$LIBERO_HOME:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
# `ecsd.data.render_cache.resolve_bddl_file` resolves the scene the HDF5 records through
# LIBERO_HOME, and LIBERO is only importable when the checkout is on PYTHONPATH: both have to be
# exported, not just assigned.
export LIBERO_HOME

# LIBERO prompts on stdin for a dataset location when $LIBERO_CONFIG_PATH/config.yaml is missing,
# and a pod has no stdin to answer with: it dies in `input()` before the first render. Write the same
# config the evaluator generates (`ecsd.eval.cluster.phase_env`) once, and point LIBERO at it.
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

echo "=== $(hostname) $(date '+%F %T') commit $COMMIT ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
echo "data   $DATA_ROOT"
echo "pairs  $PAIRS_OUT"
echo "logs   $LOGS"
echo "ranks  $GPUS (K=$VARIANTS, seed=$SEED, suites=${SUITES:-all})"
echo

# One rank per EGL device: MuJoCo builds its GL context from MUJOCO_EGL_DEVICE_ID when the module
# is imported, so the variable has to be set per process, before the interpreter starts.
pids=()
for rank in $(seq 0 $((GPUS - 1))); do
    args=(--data-root "$DATA_ROOT" --out "$PAIRS_OUT" --rank "$rank" --world "$GPUS"
          --variants "$VARIANTS" --seed "$SEED")
    [ -n "$SUITES" ] && args+=(--suites "$SUITES")
    [ "$LIMIT_TASKS" -gt 0 ] && args+=(--limit-tasks "$LIMIT_TASKS")
    MUJOCO_EGL_DEVICE_ID=$rank "$PYTHON" "$HERE/build_pairs.py" "${args[@]}" \
        > "$LOGS/rank${rank}.log" 2>&1 &
    pids+=($!)
    echo "started rank $rank (pid ${pids[-1]}, EGL device $rank) -> $LOGS/rank${rank}.log"
done

failed=0
for rank in $(seq 0 $((GPUS - 1))); do
    if ! wait "${pids[$rank]}"; then
        echo "rank $rank FAILED; tail of its log:" >&2
        tail -n 20 "$LOGS/rank${rank}.log" >&2
        failed=$((failed + 1))
    fi
done

echo
echo "=== merging part manifests ==="
merge_args=(--data-root "$DATA_ROOT" --out "$PAIRS_OUT" --merge --commit "$COMMIT")
[ -n "$SUITES" ] && merge_args+=(--suites "$SUITES")
"$PYTHON" "$HERE/build_pairs.py" "${merge_args[@]}" 2>&1 | tee "$LOGS/merge.log"
merge_status=${PIPESTATUS[0]}

if [ "$failed" -ne 0 ]; then
    echo "$failed rank(s) failed; the merge above covers what was built" >&2
    exit 1
fi
[ "$merge_status" -eq 0 ] || exit "$merge_status"

echo
echo "=== done $(date '+%F %T') ==="
"$PYTHON" - "$PAIRS_OUT" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
build = json.loads((root / "build.json").read_text())
print(f"{'suite':16s} {'tasks':>5s} {'episodes':>9s} {'frames':>8s} {'seconds':>8s}")
for name, entry in build["suites"].items():
    print(f"{name:16s} {entry['tasks']:5d} {entry['episodes']:9d} {entry['frames']:8d} "
          f"{entry['seconds']:8.0f}")
totals = build["totals"]
print(f"{'ALL':16s} {'':5s} {totals['episodes']:9d} {totals['frames']:8d} "
      f"{totals['task_seconds']:8.0f}")
print("categories:", json.dumps(totals["by_category"], sort_keys=True))
PY
