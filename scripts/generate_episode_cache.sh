#!/usr/bin/env bash
# Generate the physical-state episode cache on N GPUs, one process per GPU.
#
# Method: docs/PAIRED_FLOW_SD.md §14. The cache is what lets the training job run without a
# simulator at all, so this is the expensive half done once and the training half left cheap.
#
#   bash scripts/generate_episode_cache.sh --out /nfs/.../state_cache_v1
#   bash scripts/generate_episode_cache.sh --out ... --gpus 4 --tasks-per-suite 1 --episodes 8
#   bash scripts/generate_episode_cache.sh --out ... --dry-run
#
# Each shard writes into `$OUT/shard_XX/` and `EpisodeCache` reads the tree recursively, so
# there is nothing to merge. A shard that finds no task still writes an empty manifest, which
# is what keeps `--shards 8 --tasks 3` from hanging on a worker with nothing to do.
#
# Requires a machine with EGL (a training pod or a workstation): generation is MuJoCo
# rendering, not model compute, so it does not need a big GPU -- but it does need one.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

usage() {
    cat >&2 <<'EOF'
usage: generate_episode_cache.sh --out DIR [options]

  --out DIR            cache root (required); shards go to DIR/shard_XX
  --gpus N             GPUs available (default 8)
  --shards N           parallel workers (default = --gpus). Rollouts are CPU bound, so on a
                       small box more shards than GPUs is the way to use the cores: shard k
                       renders on GPU k % gpus.
  --episodes N         accepted episodes per task (default 12)
  --variants N         Level-2 re-renders per episode (default 2)
  --resolution N       render size (default 224; 128 is ~3x cheaper and ~4x smaller)
  --tasks-per-suite N  tasks taken from each suite of the data mix (default 2)
  --data-mix NAME      default openpi_libero_all
  --attempts N         rollouts per task before giving up (default 6 x --episodes)
  --mix SPEC           source mix, default robot_init:1.0,object_layout:0.0
  --seed N             default 0
  --pos-gain F         reference tracking gain for the generator (default 1.0)
  --shard-only K       run shard K alone (the script does this internally)
  --dry-run            print the resolved command per shard and exit
  -h, --help           this text
EOF
}

OUT=""
GPUS=8
SHARDS=""
POS_GAIN=1.0
EPISODES=12
VARIANTS=2
RESOLUTION=224
TASKS_PER_SUITE=2
DATA_MIX=openpi_libero_all
ATTEMPTS=0
MIX=robot_init:1.0,object_layout:0.0
SEED=0
SHARD_ONLY=""
DRYRUN=0

while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --shards) SHARDS="$2"; shift 2 ;;
        --pos-gain) POS_GAIN="$2"; shift 2 ;;
        --episodes) EPISODES="$2"; shift 2 ;;
        --variants) VARIANTS="$2"; shift 2 ;;
        --resolution) RESOLUTION="$2"; shift 2 ;;
        --tasks-per-suite) TASKS_PER_SUITE="$2"; shift 2 ;;
        --data-mix) DATA_MIX="$2"; shift 2 ;;
        --attempts) ATTEMPTS="$2"; shift 2 ;;
        --mix) MIX="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --shard-only) SHARD_ONLY="$2"; shift 2 ;;
        --dry-run) DRYRUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

[ -n "${OUT}" ] || { usage; exit 2; }
[ -n "${SHARDS}" ] || SHARDS="${GPUS}"
REPO_ROOT="${REPO}"

# Machine paths: same .env the training scripts read.
if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${REPO_ROOT}/.env"
    set +a
fi

LIBC_ENV=${LIBC_ENV:-/nfs/ofs-llm-ssd/user/shengrenren_i/envs/bin}
LIBERO_HOME=${LIBERO_HOME:?LIBERO_HOME is not set (see .env.example)}
DATA_ROOT=${DATA_ROOT:?DATA_ROOT is not set (see .env.example)}
BDDL_ROOT=${BDDL_ROOT:-${LIBERO_HOME}/libero/libero/bddl_files}

# The EGL setup the eval scripts already need: without the vendor json, eglQueryDevicesEXT()
# returns nothing and MuJoCo renders through mesa on the CPU (~13x slower).
export MUJOCO_GL=${MUJOCO_GL:-egl}
for vendor in "${LIBC_ENV}/share/glvnd/egl_vendor_nvidia.d" "${LIBC_ENV}/share/glvnd/egl_vendor.d"; do
    if [ -d "${vendor}" ]; then export __EGL_VENDOR_LIBRARY_DIRS="${vendor}"; break; fi
done
export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${LIBERO_HOME}:${REPO_ROOT}:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUT}"

run_shard() {
    local shard="$1"
    local shard_dir="${OUT}/shard_$(printf '%02d' "${shard}")"
    local log="${OUT}/shard_$(printf '%02d' "${shard}").log"
    local extra=()
    [ "${ATTEMPTS}" != "0" ] && extra+=(--attempts "${ATTEMPTS}")
    echo "[shard ${shard}] GPU $(( shard % GPUS )) -> ${shard_dir} (log ${log})" >&2
    MUJOCO_EGL_DEVICE_ID="$(( shard % GPUS ))" \
    CUDA_VISIBLE_DEVICES="$(( shard % GPUS ))" \
    "${REPO_ROOT}/.venv/bin/python" "${REPO_ROOT}/tools/generate_episodes.py" \
        --out "${shard_dir}" \
        --libero-home "${LIBERO_HOME}" \
        --bddl-root "${BDDL_ROOT}" \
        --data-root "${DATA_ROOT}" \
        --data-mix "${DATA_MIX}" \
        --tasks-per-suite "${TASKS_PER_SUITE}" \
        --episodes "${EPISODES}" \
        --variants "${VARIANTS}" \
        --resolution "${RESOLUTION}" \
        --mix "${MIX}" \
        --seed "${SEED}" \
        --pos-gain "${POS_GAIN}" \
        --shards "${SHARDS}" --shard "${shard}" \
        --overwrite \
        ${extra[@]+"${extra[@]}"} >"${log}" 2>&1
}

if [ -n "${SHARD_ONLY}" ]; then
    run_shard "${SHARD_ONLY}"
    exit 0
fi

if [ "${DRYRUN}" = "1" ]; then
    echo "would launch ${SHARDS} shard(s) on ${GPUS} GPU(s): ${EPISODES} episodes/task x ${TASKS_PER_SUITE} tasks/suite" >&2
    echo "  out=${OUT} variants=${VARIANTS} resolution=${RESOLUTION} mix=${MIX}" >&2
    echo "  MUJOCO_EGL_DEVICE_ID=0..$((GPUS - 1)) (shard k -> k % ${GPUS}), pos-gain ${POS_GAIN}" >&2
    exit 0
fi

# A shard per GPU is only parallel if the GPUs exist: with more shards than devices, the
# extra ones fail at env creation (MuJoCo reads MUJOCO_EGL_DEVICE_ID once), which is a
# confusing way to find out. Check first.
available=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
if [ "${GPUS}" -gt "${available}" ]; then
    echo "only ${available} GPU(s) visible here but --gpus ${GPUS} was asked for." >&2
    echo "Re-run with --gpus ${available}, or submit this script on the 8-GPU host:" >&2
    echo "  bash scripts/generate_episode_cache.sh --out ${OUT} --gpus ${available}" >&2
    exit 2
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | head -"${GPUS}"
echo "=== generating: ${SHARDS} shard(s) on ${GPUS} GPU(s), ${EPISODES} episodes/task, ${TASKS_PER_SUITE} task(s)/suite, pos-gain ${POS_GAIN} ===" >&2
started=$(date +%s)

pids=()
for shard in $(seq 0 $((SHARDS - 1))); do
    run_shard "${shard}" &
    pids+=($!)
done

# Exit code 3 means "ran fine, accepted nothing" (a task this controller cannot reproduce).
# Sharding 8 tasks over 8 shards makes that a per-shard outcome, not a failed generation run.
status=0
unfruitful=0
for pid in "${pids[@]}"; do
    rc=0
    wait "${pid}" || rc=$?
    if [ "${rc}" = "3" ]; then
        unfruitful=$((unfruitful + 1))
        continue
    fi
    [ "${rc}" != "0" ] && status="${rc}"
done
elapsed=$(( $(date +%s) - started ))

# Nothing is merged: EpisodeCache globs the tree. Report what landed, per shard.
"${REPO_ROOT}/.venv/bin/python" - "${OUT}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
total = 0
per_task: dict[str, int] = {}
for manifest_path in sorted(root.rglob("manifest.json")):
    data = json.loads(manifest_path.read_text())
    shard_total = data.get("episodes", 0)
    total += shard_total
    for row in data.get("tasks", []):
        per_task[row["task"]] = per_task.get(row["task"], 0) + row["accepted"]
    print(f"  {manifest_path.parent.name}: {shard_total} episode(s)")
missing = [name for name, count in per_task.items() if count == 0]
if per_task:
    print(f"\n{total} episode(s) over {len(per_task)} task(s) -> {root}")
    for name, count in sorted(per_task.items(), key=lambda kv: -kv[1]):
        print(f"  {count:>3}  {name[:60]}")
    if missing:
        print(f"\n{len(missing)} task(s) produced nothing and are absent from the cache:")
        for name in missing:
            print(f"  - {name[:60]}")
else:
    print(f"no episodes in {root}", file=sys.stderr)
    raise SystemExit(1)
PY

if [ "${unfruitful}" != "0" ]; then
    echo "${unfruitful} shard(s) ran cleanly and accepted no episode (see the task list above)" >&2
fi
echo "elapsed: ${elapsed}s" >&2
if [ "${status}" != "0" ]; then
    echo "at least one shard exited non-zero; check ${OUT}/shard_*.log" >&2
    exit "${status}"
fi
echo
echo "next:" >&2
echo "  bash scripts/cluster_train_pi05_pfsd.sh run --sd-weight 1.0 --run-id pfsd_state_cached \\" >&2
echo "      --state-share 0.2 --state-cache ${OUT} \\" >&2
echo "      --state-statistics \$RUN_ROOT_DIR/pfsd_w1.0/dataset_statistics.json" >&2
