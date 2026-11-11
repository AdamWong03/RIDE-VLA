#!/usr/bin/env bash
# LIBERO-plus zero-shot evaluation (unseen perturbations): batched server + shards.
#
#   bash scripts/eval_libero_plus.sh --ckpt <run>/checkpoints/steps_30000_pytorch_model.pt \
#        --gpus 8 --shards 6
#   bash scripts/eval_libero_plus.sh --ckpt ... --suite libero_goal --gpus 2
#   bash scripts/eval_libero_plus.sh --ckpt ... --suite libero_10 --from 1794 --max-tasks 40  # smoke
#   bash scripts/eval_libero_plus.sh --ckpt ... --gpus 8 --shards 6 --dry-run                 # plan only
#
# Topology: ONE batched policy server per GPU (`python -m ride_vla.serve`, ~9-10 GiB) plus
# K client shards per GPU sharing it. Each suite is split into contiguous 1-based task
# ranges, ceil(tasks / (gpus_per_suite * shards)) per shard, so ~2500 tasks with 8 GPUs x
# 6 shards = ~210 tasks per worker instead of ~2500 on one GPU.
#
# Protocol is unchanged: 1 trial per task (LIBERO-plus convention), num_steps_wait 10,
# seed 7, unnorm_key franka; one JSON per shard with per-perturbation success counts.
#
# Rendering: EGL on the shard's own GPU (`--render gpu`, default). That needs the NVIDIA
# EGL vendor json -- mesa's libEGL from the NFS conda env enumerates *zero* devices and
# every client dies with "MUJOCO_EGL_DEVICE_ID must be an integer between 0 and -1".
# This script sets __EGL_VENDOR_LIBRARY_DIRS the same way scripts/cluster_job.sh does and
# then runs tools/check_egl.py per GPU before starting anything (see "EGL preflight").
# `--render cpu` uses mesa llvmpipe (~13x slower per env step).
#
# Options:
#   --ckpt PATH          checkpoint (.pt inside <run>/checkpoints/)
#   --gpus N             GPUs to use (default 4); with N > suites each suite gets N/|suites|
#   --shards K           client shards per GPU (default 3; each needs ~1 CPU core)
#   --suite NAME         evaluate only this suite (repeatable to pick several; default all four)
#   --trials N           rollouts per task (default 1)
#   --from N             1-based first task id (resume / partial runs)
#   --max-tasks N        cap tasks per shard (smoke)
#   --render gpu|cpu     rendering backend (default gpu)
#   --max-batch N        server batch size (default 8)
#   --batch-window-ms N  how long the server waits to batch concurrent requests (default 15)
#   --compile 0|1        compile the denoise step (default 1)
#   --base-port N        first server port (default 6694)
#   --action-chunk-size K
#                        actions executed open-loop before re-querying the policy
#                        (default 0 = the model's own chunk, 8 = the official behaviour).
#                        LIBERO-plus's issue thread compares 5 and 10 for pi0 and moves several
#                        points, so state it whenever a number is quoted.
#   --tag NAME           write into results/libero_plus_<NAME>/ instead of rotating the
#                        existing ones (use it for a per-category re-evaluation)
#   --categories LIST    comma-separated perturbation tracks to evaluate, e.g.
#                        "Robot Initial States" (default: all seven). One track is 15-17% of
#                        the instances, so re-measuring Robot-Init costs ~1.3 h, not 8.3 h.
#   --reduced-shape 0|1  serve 2 camera views + 150-token prompt (default 1, numerically inert)
#   --keep-old-results   do not archive previous *.json / *.log in the result dir
#   --queue              drain one shared task queue instead of a static per-suite split
#   --chunk N            tasks per queue claim (default 20; 1 = finest balance, but each
#                        claim pays ~12 s of client start-up)
#   --dry-run            print the plan and exit
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

_PRE_CKPT=${CKPT:-}; _PRE_LIBERO_HOME=${LIBERO_PLUS_HOME:-}
if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${REPO_ROOT}/.env"
    set +a
fi
[ -n "${_PRE_CKPT}" ] && CKPT=${_PRE_CKPT}
[ -n "${_PRE_LIBERO_HOME}" ] && LIBERO_PLUS_HOME=${_PRE_LIBERO_HOME}

ENV_PATH=${RIDEVLA_ENV:-${REPO_ROOT}/.venv}
LIBC_ENV=${LIBC_ENV:-}
STARVLA_DIR="${REPO_ROOT}/third_party/starVLA"
PY="${ENV_PATH}/bin/python"

CKPT=${CKPT:-}
LIBERO_HOME=${LIBERO_PLUS_HOME:-}
LIBERO_PYTHON=${LIBERO_PYTHON:-${ENV_PATH}/bin/python}
NUM_GPUS=${NUM_GPUS:-4}
SHARDS=${SHARDS:-3}
MAX_BATCH=${MAX_BATCH:-8}
# How long the server waits to collect concurrent requests into one batch. With one
# shard per GPU this only adds latency; with 5+ shards it is what makes batching happen
# at all (requests arrive ~70 ms apart, so a 4 ms window almost never catches two ->
# "mean batch 1.1" and a single-threaded server capped at ~10 req/s).
BATCH_WINDOW_MS=${BATCH_WINDOW_MS:-15}
COMPILE=${COMPILE:-1}
COMPILE_MODE=${COMPILE_MODE:-reduce-overhead}
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-1}
SEED=${SEED:-7}
FRAMEWORK_NAME=${FRAMEWORK_NAME:-PI05Intent}
REDUCED_SHAPE=${REDUCED_SHAPE:-1}
RENDER=${RENDER:-gpu}
FIRST_TASK=1
MAX_TASKS=-1
BASE_PORT=${BASE_PORT:-6694}
CATEGORIES=${CATEGORIES:-}
TAG=${TAG:-}
ACTION_CHUNK_SIZE=${ACTION_CHUNK_SIZE:-0}
QUEUE=${QUEUE:-0}
CHUNK=${CHUNK:-20}
DRYRUN=${DRYRUN:-0}
SUITE_GIVEN=0
KEEP_OLD_RESULTS=${KEEP_OLD_RESULTS:-0}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --ckpt) CKPT=$2; shift 2 ;;
        --gpus) NUM_GPUS=$2; shift 2 ;;
        --shards) SHARDS=$2; shift 2 ;;
        --suite)  # first --suite replaces the default list, later ones add to it
                 if [ "${SUITE_GIVEN}" = "0" ]; then SUITES=$2; SUITE_GIVEN=1; else SUITES="${SUITES} $2"; fi
                 shift 2 ;;
        --suites) SUITES=$2; shift 2 ;;
        --trials) NUM_TRIALS_PER_TASK=$2; shift 2 ;;
        --from) FIRST_TASK=$2; shift 2 ;;
        --max-tasks) MAX_TASKS=$2; shift 2 ;;
        --render) RENDER=$2; shift 2 ;;
        --max-batch) MAX_BATCH=$2; shift 2 ;;
        --batch-window-ms) BATCH_WINDOW_MS=$2; shift 2 ;;
        --compile) COMPILE=$2; shift 2 ;;
        --base-port) BASE_PORT=$2; shift 2 ;;
        --categories) CATEGORIES=$2; shift 2 ;;
        --tag) TAG=$2; shift 2 ;;
        --action-chunk-size) ACTION_CHUNK_SIZE=$2; shift 2 ;;
        --framework-name) FRAMEWORK_NAME=$2; shift 2 ;;
        --reduced-shape) REDUCED_SHAPE=$2; shift 2 ;;
        --keep-old-results) KEEP_OLD_RESULTS=1; shift ;;
        --queue) QUEUE=1; shift ;;
        --chunk) CHUNK=$2; shift 2 ;;
        --dry-run) DRYRUN=1; shift ;;
        *) echo "unknown option: $1 (see the header of this script)" >&2; exit 2 ;;
    esac
done

if [ "${NUM_TRIALS_PER_TASK}" -gt 1 ]; then
    echo "WARNING: the LIBERO-plus protocol is 1 trial per task; --trials ${NUM_TRIALS_PER_TASK}" >&2
    echo "         multiplies the wall clock by ${NUM_TRIALS_PER_TASK}x (10k tasks -> ~${NUM_TRIALS_PER_TASK}0k rollouts)," >&2
    echo "         and tasks that ship a single initial state are clamped to 1 rollout client-side." >&2
fi

if [ -z "${CKPT}" ] || [ -z "${LIBERO_HOME}" ]; then
    echo "Set CKPT and LIBERO_PLUS_HOME in .env, or pass --ckpt (see .env.example)." >&2
    exit 1
fi

# Keep the client-side patches applied (idempotent, same convention as upstream).
# One snapshot instead of the older per-topic patches: those were strict subsets and stopped
# applying once the same files gained the category filter and the robot-init fix.
for PATCH in "${REPO_ROOT}/patches/starVLA-local-changes.patch"; do
    [ -f "${PATCH}" ] || continue
    if [ -n "$(git -C "${STARVLA_DIR}" status --porcelain)" ]; then
        # A dirty submodule means the tree is already newer than the recorded patch (or under
        # active edit). Applying on top fails and looks like a corrupt patch, so leave it alone.
        echo "third_party/starVLA has uncommitted changes; using them as-is (patch not applied)" >&2
    elif git -C "${STARVLA_DIR}" apply --reverse --check "${PATCH}" 2>/dev/null; then
        :  # already applied
    else
        git -C "${STARVLA_DIR}" apply "${PATCH}"
        echo "applied $(basename "${PATCH}")"
    fi
done

export PYTHONPATH="${LIBERO_HOME}:${STARVLA_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}/libero"
export LIBERO_HOME
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
fi

# --- EGL vendor selection (same recipe as scripts/cluster_job.sh) --------------
# The NFS conda env provides the EGL loader; which driver it dispatches to is decided by
# the vendor json directory. Without the NVIDIA one, eglQueryDevicesEXT() is empty and
# every client fails with "MUJOCO_EGL_DEVICE_ID ... between 0 and -1".
if [ "${RENDER}" = "gpu" ]; then
    if [ -d "${LIBC_ENV}/share/glvnd/egl_vendor_nvidia.d" ]; then
        export __EGL_VENDOR_LIBRARY_DIRS="${LIBC_ENV}/share/glvnd/egl_vendor_nvidia.d"
    else
        unset __EGL_VENDOR_LIBRARY_DIRS
    fi
else
    export __EGL_VENDOR_LIBRARY_DIRS="${LIBC_ENV}/share/glvnd/egl_vendor.d"
    unset MUJOCO_EGL_DEVICE_ID
fi
export DS_ACCELERATOR=cuda
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

MODEL_ROOT=$(echo "${CKPT}" | awk -F'/checkpoints/' '{print $1}')
FOLDER_NAME=$(echo "${CKPT}" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
TAG_SUFFIX=""
[ -n "${TAG}" ] && TAG_SUFFIX="_${TAG}"
# `--tag` puts a run in its own result directory instead of archiving the previous one. A
# category re-evaluation (see --categories) is a *different* measurement of the same
# checkpoint, and rotating the full-run JSONs into `prev_*/` while re-aggregating is a way to
# report two half-states; a tag keeps them apart.
LOG_DIR="${MODEL_ROOT}/results/libero_plus${TAG_SUFFIX}/logs/${FOLDER_NAME}"
mkdir -p "${LOG_DIR}"

# A previous run's JSONs would otherwise be summed into this run's summary.

cd "${REPO_ROOT}"

SERVER_ARGS=(
    --ckpt_path "${CKPT}"
    --use_bf16
    --framework_name "${FRAMEWORK_NAME}"
    --max_batch "${MAX_BATCH}"
    --batch_window_ms "${BATCH_WINDOW_MS}"
    --compile "${COMPILE}"
    --compile_mode "${COMPILE_MODE}"
    --warmup 1
)
if [ "${REDUCED_SHAPE}" = "1" ]; then
    SERVER_ARGS+=(
        --config_override "framework.image_keys=[base_0_rgb,left_wrist_0_rgb]"
        --config_override "framework.max_token_len=150"
    )
fi

n_tasks() {
    LIBERO_HOME="${LIBERO_HOME}" "${PY}" - "$1" <<'PY'
import json, os, sys
path = os.path.join(os.environ["LIBERO_HOME"], "libero", "libero", "benchmark", "task_classification.json")
print(len(json.load(open(path))[sys.argv[1]]))
PY
}

read -ra SUITE_ARR <<< "${SUITES}"

NUM_SUITES=${#SUITE_ARR[@]}
GPUS_PER_SUITE=$(( NUM_GPUS / NUM_SUITES ))
[ "${GPUS_PER_SUITE}" -lt 1 ] && GPUS_PER_SUITE=1

# ---- plan (also the dry-run output) -----------------------------------------
PLAN=()       # "suite gpu port per_gpu my_start"
plan_episodes=0
declare -A SUITE_TOTAL
gpu=0
for SUITE in "${SUITE_ARR[@]}"; do
    total=$(n_tasks "${SUITE}")
    SUITE_TOTAL[${SUITE}]=${total}
    start_from=${FIRST_TASK}; [ "${start_from}" -lt 1 ] && start_from=1
    remaining=$(( total - start_from + 1 ))
    [ "${MAX_TASKS}" -gt 0 ] && [ "${MAX_TASKS}" -lt "${remaining}" ] && remaining=${MAX_TASKS}
    per_gpu=$(( (remaining + GPUS_PER_SUITE - 1) / GPUS_PER_SUITE ))
    for g in $(seq 0 $((GPUS_PER_SUITE - 1))); do
        my_start=$(( start_from + g * per_gpu ))
        [ "${my_start}" -le "${total}" ] || continue
        PLAN+=("${SUITE} ${gpu} $((BASE_PORT + gpu)) ${per_gpu} ${my_start}")
        plan_episodes=$(( plan_episodes + per_gpu * NUM_TRIALS_PER_TASK ))
        gpu=$((gpu + 1))
    done
    NUM_PLACED=$(( ${NUM_PLACED:-0} + 1 ))
    if [ "${gpu}" -ge "${NUM_GPUS}" ]; then
        break
    fi
done
[ "${#PLAN[@]}" -eq 0 ] && { echo "empty plan" >&2; exit 1; }
if [ "${NUM_PLACED:-0}" -lt "${NUM_SUITES}" ]; then
    echo "WARNING: ${NUM_GPUS} GPU(s) cannot cover all ${NUM_SUITES} suites at ${GPUS_PER_SUITE} GPU(s) each;" >&2
    echo "         planned ${NUM_PLACED}/${NUM_SUITES} suite(s); run the remaining ones in a second invocation" >&2
    echo "         (e.g. --gpus $(( NUM_GPUS / GPUS_PER_SUITE )) --suite <remaining suite>)." >&2
fi

echo "plan: ${#PLAN[@]} GPU group(s), ${SHARDS} shard(s)/GPU, ${GPUS_PER_SUITE} GPU(s) per suite"
echo "      suites: ${SUITES}"
echo "      logs:   ${LOG_DIR}"

if [ "${DRYRUN}" = "1" ]; then
    echo
    echo "--- plan (dry run) ---"
    echo "ckpt        ${CKPT}"
    echo "framework   ${FRAMEWORK_NAME}   reduced_shape=${REDUCED_SHAPE}  compile=${COMPILE}/${COMPILE_MODE}  max_batch=${MAX_BATCH}"
    echo "trials/task ${NUM_TRIALS_PER_TASK}   seed ${SEED}   render ${RENDER}"
    for entry in "${PLAN[@]}"; do
        read -r suite g port per_gpu my_start <<< "${entry}"
        if [ "${QUEUE}" = "1" ]; then
            printf '%-14s GPU %-2s port %-5s | shared queue (chunk %s), %s worker(s)/GPU\n' \
                "queue" "${g}" "${port}" "${CHUNK}" "${SHARDS}"
            continue
        fi
        chunk=$(( (per_gpu + SHARDS - 1) / SHARDS ))
        printf '%-14s GPU %-2s port %-5s | tasks %s..%s |' "${suite}" "${g}" "${port}" \
            "${my_start}" "$((my_start + per_gpu - 1))"
        for shard in $(seq 0 $((SHARDS - 1))); do
            s=$(( my_start + shard * chunk ))
            [ "${s}" -gt $(( my_start + per_gpu - 1 )) ] && break
            mask=$(( my_start + per_gpu - s ))
            [ "${mask}" -gt "${chunk}" ] && mask=${chunk}
            printf ' %s+%s' "${s}" "${mask}"
        done
        echo
    done
    echo "episodes    ${plan_episodes} total (approx)"
    exit 0
fi

# Archive stale results -- but only for the suites this invocation is about to run, so
# that re-running one suite's task ranges (a tail fix) cannot swallow the finished
# JSONs of the other suites. Pass --keep-old-results to not archive at all.
if [ "${KEEP_OLD_RESULTS}" != "1" ]; then
    STALE=()
    for s in "${SUITE_ARR[@]}"; do
        for f in "${LOG_DIR}/${s}_from"*.json "${LOG_DIR}/${s}_from"*.log; do
            [ -f "${f}" ] && STALE+=("${f}")
        done
    done
    if [ "${#STALE[@]}" -gt 0 ]; then
        ARCHIVE="${LOG_DIR}/prev_$(date +%Y%m%d_%H%M%S)"
        mkdir -p "${ARCHIVE}"
        mv "${STALE[@]}" "${ARCHIVE}/" 2>/dev/null || true
        echo "archived ${#STALE[@]} previous result(s) for ${SUITES} -> ${ARCHIVE}"
    fi
fi

# ---- preflight: EGL must see this GPU --------------------------------------
if [ "${RENDER}" = "gpu" ]; then
    echo "--- EGL preflight (__EGL_VENDOR_LIBRARY_DIRS=${__EGL_VENDOR_LIBRARY_DIRS:-unset}) ---"
    egl_ok=1
    for entry in "${PLAN[@]}"; do
        read -r suite g port per_gpu my_start <<< "${entry}"
        n=$(MUJOCO_EGL_DEVICE_ID="${g}" "${PY}" "${REPO_ROOT}/tools/check_egl.py" --count 2>/dev/null) || n=0
    n=${n:-0}
        printf '  GPU %-2s EGL devices %s\n' "${g}" "${n}"
        if [ "${n}" -le "${g}" ]; then egl_ok=0; fi
    done
    if [ "${egl_ok}" != "1" ]; then
        "${PY}" "${REPO_ROOT}/tools/check_egl.py" >&2 || true
        echo "EGL cannot see the requested GPUs; see the message above. Use --render cpu to fall back." >&2
        exit 3
    fi
    MUJOCO_EGL_DEVICE_ID=0 "${PY}" - 2>/dev/null <<'PY' || true
import mujoco.egl as egl
from OpenGL import GL
ctx = egl.GLContext(64, 64); ctx.make_current()
print("  renderer:", GL.glGetString(GL.GL_RENDERER).decode())
PY
fi

SERVER_PIDS=()
CLIENT_PIDS=()
ALL_PIDS=()
cleanup() { for pid in "${ALL_PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done; }
trap cleanup EXIT

# ---- phase 1: start every server (in parallel), phase 2: wait for their ports --
for entry in "${PLAN[@]}"; do
    read -r suite g port per_gpu my_start <<< "${entry}"
    echo "=== ${suite}: GPU ${g}, port ${port}, tasks ${my_start}..$((my_start + per_gpu - 1)) in ${SHARDS} shard(s) ==="
    CUDA_VISIBLE_DEVICES="${g}" \
        "${PY}" -m ride_vla.serve "${SERVER_ARGS[@]}" --port "${port}" \
        > "${LOG_DIR}/server_${suite}_gpu${g}.log" 2>&1 &
    SERVER_PIDS+=($!); ALL_PIDS+=($!)
done

echo "--- waiting for ${#SERVER_PIDS[@]} policy server(s) (checkpoint load) ---"
for idx in "${!PLAN[@]}"; do
    read -r suite g port per_gpu my_start <<< "${PLAN[$idx]}"
    server_pid=${SERVER_PIDS[$idx]}
    for _ in $(seq 1 1200); do
        (echo > "/dev/tcp/127.0.0.1/${port}") 2>/dev/null && break
        kill -0 "${server_pid}" 2>/dev/null || break
        sleep 2
    done
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        echo "policy server for ${suite} on GPU ${g} died; see ${LOG_DIR}/server_${suite}_gpu${g}.log" >&2
        tail -30 "${LOG_DIR}/server_${suite}_gpu${g}.log" >&2 || true
        exit 1
    fi
done

# ---- phase 3: shards --------------------------------------------------------
if [ "${QUEUE}" = "1" ]; then
    QUEUE_FILE="${LOG_DIR}/queue.tsv"
    COUNTER="${LOG_DIR}/queue.counter"
    LOCK="${LOG_DIR}/queue.lock"
    : > "${QUEUE_FILE}"
    for SUITE in "${SUITE_ARR[@]}"; do
        total=$(n_tasks "${SUITE}")
        start_from=${FIRST_TASK}; [ "${start_from}" -lt 1 ] && start_from=1
        remaining=$(( total - start_from + 1 ))
        [ "${MAX_TASKS}" -gt 0 ] && [ "${MAX_TASKS}" -lt "${remaining}" ] && remaining=${MAX_TASKS}
        last=$(( start_from + remaining - 1 ))
        for ((start = start_from; start <= last; start += CHUNK)); do
            count=$(( last - start + 1 ))
            [ "${count}" -gt "${CHUNK}" ] && count=${CHUNK}
            printf '%s\t%s\t%s\n' "${SUITE}" "${start}" "${count}" >> "${QUEUE_FILE}"
        done
    done
    QUEUE_LEN=$(wc -l < "${QUEUE_FILE}")
    echo 0 > "${COUNTER}"
    WORKERS=$(( ${#PLAN[@]} * SHARDS ))
    echo "=== queue: ${QUEUE_LEN} chunk(s) of <=${CHUNK} task(s) over ${#PLAN[@]} GPU(s) x ${SHARDS} worker(s) = ${WORKERS} ==="
    for w in $(seq 0 $((WORKERS - 1))); do
        g=$(( w % ${#PLAN[@]} ))
        port=$(( BASE_PORT + g ))
        (
            # `set +e` in the worker: a bookkeeping hiccup must not remove a worker for the
            # rest of the run (that is exactly one chunk of the benchmark never evaluated).
            set +e
            while :; do
                until mkdir "${LOCK}" 2>/dev/null; do
                    if [ -n "$(find "${LOCK}" -maxdepth 0 -mmin +5 -print -quit 2>/dev/null)" ]; then
                        rmdir "${LOCK}" 2>/dev/null
                    fi
                    sleep 0.1
                done
                claimed=$(cat "${COUNTER}" 2>/dev/null)
                case "${claimed}" in ''|*[!0-9]*) rmdir "${LOCK}" 2>/dev/null; sleep 0.1; continue ;; esac
                if [ "${claimed}" -ge "${QUEUE_LEN}" ]; then rmdir "${LOCK}" 2>/dev/null; break; fi
                echo $(( claimed + 1 )) > "${COUNTER}"
                rmdir "${LOCK}" 2>/dev/null
                line=$(sed -n "$(( claimed + 1 ))p" "${QUEUE_FILE}" 2>/dev/null)
                IFS=$'\t' read -r suite start count <<< "${line}"
                if [ -z "${suite:-}" ] || [ -z "${start:-}" ]; then
                    echo "[worker ${w} gpu${g}] claim ${claimed} unreadable: '${line}'" >&2
                    continue
                fi
                (
                    cd "${STARVLA_DIR}" && MUJOCO_EGL_DEVICE_ID="${g}" \
                        "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO-plus/eval_files/eval_libero.py \
                        --args.pretrained-path "${CKPT}" \
                        --args.host 127.0.0.1 --args.port "${port}" \
                        --args.task-suite-name "${suite}" \
                        --args.task-start "${start}" \
                        --args.max-tasks "${count}" \
                        --args.categories "${CATEGORIES}" \
                        --args.action-chunk-size "${ACTION_CHUNK_SIZE}" \
                        --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
                        --args.num-steps-wait 10 \
                        --args.seed "${SEED}" \
                        --args.unnorm-key franka \
                        --args.log-path "${LOG_DIR}" \
                        --args.video-out-path "${LOG_DIR}/videos/${suite}_from${start}"
                ) > "${LOG_DIR}/${suite}_from${start}.log" 2>&1
                status=$?
                echo "[worker ${w} gpu${g}] ${suite} from${start} x${count}: exit ${status}"
            done
        ) &
        CLIENT_PIDS+=($!); ALL_PIDS+=($!)
    done
else
for entry in "${PLAN[@]}"; do
    read -r suite g port per_gpu my_start <<< "${entry}"
    chunk=$(( (per_gpu + SHARDS - 1) / SHARDS ))
    for shard in $(seq 0 $((SHARDS - 1))); do
        s=$(( my_start + shard * chunk ))
        [ "${s}" -gt $(( my_start + per_gpu - 1 )) ] && break
        mask=$(( my_start + per_gpu - s ))
        [ "${mask}" -gt "${chunk}" ] && mask=${chunk}
        (
            cd "${STARVLA_DIR}" && MUJOCO_EGL_DEVICE_ID="${g}" \
                "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO-plus/eval_files/eval_libero.py \
                --args.pretrained-path "${CKPT}" \
                --args.host 127.0.0.1 --args.port "${port}" \
                --args.task-suite-name "${suite}" \
                --args.task-start "${s}" \
                --args.max-tasks "${mask}" \
                --args.categories "${CATEGORIES}" \
                --args.action-chunk-size "${ACTION_CHUNK_SIZE}" \
                --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
                --args.num-steps-wait 10 \
                --args.seed "${SEED}" \
                --args.unnorm-key franka \
                --args.log-path "${LOG_DIR}" \
                --args.video-out-path "${LOG_DIR}/videos/${suite}_from${s}"
        ) > "${LOG_DIR}/${suite}_from${s}.log" 2>&1 &
        CLIENT_PIDS+=($!); ALL_PIDS+=($!)
    done
done
fi

echo
echo "=== waiting for ${#CLIENT_PIDS[@]} shard(s) ==="
failed=0
for pid in "${CLIENT_PIDS[@]}"; do
    if ! wait "${pid}"; then failed=$((failed + 1)); fi
done
for pid in "${SERVER_PIDS[@]}"; do kill "${pid}" 2>/dev/null || true; done
ALL_PIDS=()
if [ "${failed}" -gt 0 ]; then
    echo "WARNING: ${failed} shard(s) exited non-zero; check ${LOG_DIR}" >&2
    grep -l "Traceback (most recent call last)" "${LOG_DIR}"/*.log 2>/dev/null | head -5 >&2 || true
fi

echo
echo "==================== summary (${LOG_DIR}) ===================="
"${PY}" - "${LOG_DIR}" "${SUITE_ARR[@]}" <<'PY'
import glob, json, os, sys

log_dir, suites = sys.argv[1], sys.argv[2:]
grand_ok = grand_n = 0
for suite in suites:
    rows = {}
    files = sorted(glob.glob(os.path.join(log_dir, suite + "*.json")))
    if not files:
        logs = sorted(glob.glob(os.path.join(log_dir, suite + "_from*.log")))
        tail = ""
        if logs:
            lines = [l for l in open(logs[0], errors="replace").read().strip().splitlines() if l.strip()]
            tail = (lines[-1][:160] if lines else "")
        print(f"{suite:<16} NO RESULT ({len(logs)} shard log(s)) {tail}")
        continue
    for path in files:
        try:
            payload = json.load(open(path))
        except Exception:
            print(f"  !! unreadable {os.path.basename(path)}")
            continue
        for category, counts in payload.items():
            agg = rows.setdefault(category, [0, 0])
            agg[0] += int(counts.get("total_count", 0))
            agg[1] += int(counts.get("success_count", 0))
    total = sum(v[0] for v in rows.values())
    ok = sum(v[1] for v in rows.values())
    grand_ok += ok
    grand_n += total
    if not total:
        print(f"{suite:<16} no result")
        continue
    print(f"{suite:<16} {ok}/{total} = {ok / total * 100:.2f}%   ({len(files)} shard file(s))")
    for category, (n, s) in sorted(rows.items(), key=lambda kv: -kv[1][1] / max(kv[1][0], 1)):
        print(f"    {category:<24}{s:>6}/{n:<6}{s / n * 100:>6.1f}%")
if grand_n:
    print(f"{'ALL':<16} {grand_ok}/{grand_n} = {grand_ok / grand_n * 100:.2f}%")
PY
