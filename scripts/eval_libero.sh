#!/usr/bin/env bash
# Full LIBERO evaluation: one batched policy server per GPU, N client shards per GPU.
#
#   bash scripts/eval_libero.sh --ckpt <run>/checkpoints/steps_30000_pytorch_model.pt \
#        --gpus 8 --shards 5 --trials 50
#   bash scripts/eval_libero.sh --ckpt ... --gpus 4 --shards 5 --trials 50
#   bash scripts/eval_libero.sh --ckpt ... --gpus 8 --shards 5 --dry-run      # plan only
#   bash scripts/eval_libero.sh --ckpt ... --suites libero_spatial --trials 1 # smoke
#   bash scripts/eval_libero.sh --ckpt ... --gpus 8 --shards 5 --queue          # work queue
#
# `--queue` replaces the static split (each suite pinned to GPUS_PER_SUITE GPUs, each GPU a
# contiguous task range) with a shared queue of (suite, task-start, count) chunks that any
# worker claims when it is free, so a GPU that finishes its range early keeps working instead
# of idling. The static split is lopsided because the suites cost very different amounts:
# libero_10 episodes are ~2x the steps of libero_spatial, so with 8 GPUs the spatial pair is
# done long before the libero_10 pair finishes. `--chunk N` sets how many consecutive tasks a
# claim covers (default 1: perfect balance, but one client start -- ~12 s of imports -- per
# task; raise it for suites with hundreds of tasks).
#
# One episode is a serial loop of env.step() (MuJoCo + EGL render, ~30 ms/step) plus one
# policy call per 8 steps, so a single shard leaves the GPU idle; shards run *episodes* in
# parallel (different task ranges, same protocol) against one batched server. Protocol is
# unchanged: --trials per task, num_steps_wait 10, seed 7, unnorm_key franka, and the
# per-suite max_steps baked into the LIBERO client (220/280/300/520).
#
# Rendering needs the NVIDIA EGL vendor json -- mesa's libEGL from the NFS conda env
# enumerates zero devices and every client dies with "MUJOCO_EGL_DEVICE_ID must be an
# integer between 0 and -1". Same recipe as scripts/cluster_job.sh, plus a preflight with
# tools/check_egl.py before any process is started.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODE=full
[[ "${1:-}" =~ ^(full|quick)$ ]] && { MODE=$1; shift; }

# Caller-provided values win over .env (whose CKPT points at the GR00T reference run).
_PRE_CKPT=${CKPT:-}; _PRE_LIBERO_HOME=${LIBERO_HOME:-}
if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${REPO_ROOT}/.env"
    set +a
fi
[ -n "${_PRE_CKPT}" ] && CKPT=${_PRE_CKPT}
[ -n "${_PRE_LIBERO_HOME}" ] && LIBERO_HOME=${_PRE_LIBERO_HOME}

ENV_PATH=${RIDEVLA_ENV:-${REPO_ROOT}/.venv}
LIBC_ENV=${LIBC_ENV:-}
STARVLA_DIR="${REPO_ROOT}/third_party/starVLA"
PY="${ENV_PATH}/bin/python"

CKPT=${CKPT:-}
LIBERO_HOME=${LIBERO_HOME:-}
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
NUM_TRIALS_PER_TASK=50
QUEUE=${QUEUE:-0}
CHUNK=${CHUNK:-1}
SEED=${SEED:-7}
FRAMEWORK_NAME=${FRAMEWORK_NAME:-PI05Intent}
REDUCED_SHAPE=${REDUCED_SHAPE:-1}
BASE_PORT=${BASE_PORT:-6694}
DRYRUN=${DRYRUN:-0}
KEEP_OLD_RESULTS=${KEEP_OLD_RESULTS:-0}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --ckpt) CKPT=$2; shift 2 ;;
        --gpus) NUM_GPUS=$2; shift 2 ;;
        --shards) SHARDS=$2; shift 2 ;;
        --max-batch) MAX_BATCH=$2; shift 2 ;;
        --batch-window-ms) BATCH_WINDOW_MS=$2; shift 2 ;;
        --compile) COMPILE=$2; shift 2 ;;
        --suites) SUITES=$2; shift 2 ;;
        --trials) NUM_TRIALS_PER_TASK=$2; shift 2 ;;
        --queue) QUEUE=1; shift ;;
        --chunk) CHUNK=$2; shift 2 ;;
        --framework-name) FRAMEWORK_NAME=$2; shift 2 ;;
        --reduced-shape) REDUCED_SHAPE=$2; shift 2 ;;
        --base-port) BASE_PORT=$2; shift 2 ;;
        --keep-old-results) KEEP_OLD_RESULTS=1; shift ;;
        --dry-run) DRYRUN=1; shift ;;
        *) echo "unknown option: $1 (see the header of this script)" >&2; exit 2 ;;
    esac
done

if [ "${MODE}" = "quick" ]; then NUM_TRIALS_PER_TASK=5; fi
if [ -z "${CKPT}" ] || [ -z "${LIBERO_HOME}" ]; then
    echo "Set CKPT and LIBERO_HOME in .env, or pass --ckpt (see .env.example)." >&2
    exit 1
fi

export PYTHONPATH="${LIBERO_HOME}:${STARVLA_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
    if [ -d "${LIBC_ENV}/share/glvnd/egl_vendor_nvidia.d" ]; then
        export __EGL_VENDOR_LIBRARY_DIRS="${LIBC_ENV}/share/glvnd/egl_vendor_nvidia.d"
    fi
fi
export DS_ACCELERATOR=cuda
# Eval is CPU-light per shard, but there are NUM_GPUS * SHARDS of them.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

MODEL_ROOT=$(echo "${CKPT}" | awk -F'/checkpoints/' '{print $1}')
FOLDER_NAME=$(echo "${CKPT}" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
LOG_DIR="${MODEL_ROOT}/results/logs/${FOLDER_NAME}"
mkdir -p "${LOG_DIR}"


# The eval client / policy wrapper fixes (state into the payload, per-key state
# normalization, action-horizon lookup for a flat pi0.5 config, --args.task-start) live
# inside the pinned submodule, so keep them as a patch and apply once per checkout.
# The superset snapshot; the older per-topic patches were subsets of it and stopped
# applying once the shared files gained further changes.
EVAL_PATCH="${REPO_ROOT}/patches/starVLA-local-changes.patch"
if [ -f "${EVAL_PATCH}" ]; then
    if [ -n "$(git -C "${STARVLA_DIR}" status --porcelain)" ]; then
        # Dirty submodule: the tree is already newer than the recorded patch (or under edit).
        echo "third_party/starVLA has uncommitted changes; using them as-is (patch not applied)" >&2
    elif ! git -C "${STARVLA_DIR}" apply --reverse --check "${EVAL_PATCH}" 2>/dev/null; then
        git -C "${STARVLA_DIR}" apply "${EVAL_PATCH}"
        echo "applied $(basename "${EVAL_PATCH}")"
    fi
fi

# The policy server reads the checkpoint's config.yaml, which stores the paraphrase bank
# as a repo-relative path -> start it from the repo root.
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

# Task count per suite: libero_{spatial,object,goal} and libero_10 all ship 10.
n_tasks() {
    case "$1" in
        libero_90) echo 90 ;;
        libero_100) echo 100 ;;
        *) echo 10 ;;
    esac
}

read -ra SUITE_ARR <<< "${SUITES}"

NUM_SUITES=${#SUITE_ARR[@]}
# More GPUs than suites -> split each suite's tasks over several GPUs
# (8 GPUs over 4 suites = 2 GPUs per suite).
GPUS_PER_SUITE=$(( NUM_GPUS / NUM_SUITES ))
[ "${GPUS_PER_SUITE}" -lt 1 ] && GPUS_PER_SUITE=1

PLAN=()
plan_episodes=0
if [ "${QUEUE}" = "1" ]; then
    # One suite-agnostic server per GPU; every task of every requested suite goes into one
    # queue that the workers drain. The server does not care which task it is asked about, so
    # nothing else changes downstream (EGL preflight, summariser, result layout).
    for g in $(seq 0 $((NUM_GPUS - 1))); do
        PLAN+=("queue ${g} $((BASE_PORT + g)) 0 0")
    done
    for SUITE in "${SUITE_ARR[@]}"; do
        plan_episodes=$(( plan_episodes + $(n_tasks "${SUITE}") * NUM_TRIALS_PER_TASK ))
    done
    NUM_PLACED=${NUM_SUITES}   # every requested suite is in the queue
else
gpu=0
for SUITE in "${SUITE_ARR[@]}"; do
    total=$(n_tasks "${SUITE}")
    per_gpu=$(( (total + GPUS_PER_SUITE - 1) / GPUS_PER_SUITE ))
    for g in $(seq 0 $((GPUS_PER_SUITE - 1))); do
        my_start=$(( 1 + g * per_gpu ))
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
fi
[ "${#PLAN[@]}" -eq 0 ] && { echo "empty plan" >&2; exit 1; }
if [ "${NUM_PLACED:-0}" -lt "${NUM_SUITES}" ]; then
    echo "WARNING: ${NUM_GPUS} GPU(s) cannot cover all ${NUM_SUITES} suites at ${GPUS_PER_SUITE} GPU(s) each;" >&2
    echo "         planned ${NUM_PLACED}/${NUM_SUITES} suite(s); run the remaining ones in a second invocation" >&2
    echo "         (e.g. --gpus $(( NUM_GPUS / GPUS_PER_SUITE )) --suite <remaining suite>)." >&2
fi

if [ "${QUEUE}" = "1" ]; then
    echo "plan: ${#PLAN[@]} GPU(s), ${SHARDS} worker(s)/GPU, shared queue (chunk ${CHUNK}), ${NUM_TRIALS_PER_TASK} trial(s)/task"
else
echo "plan: ${#PLAN[@]} GPU group(s), ${SHARDS} shard(s)/GPU, ${GPUS_PER_SUITE} GPU(s) per suite, ${NUM_TRIALS_PER_TASK} trial(s)/task"
fi
echo "      suites: ${SUITES}"
echo "      logs:   ${LOG_DIR}"

if [ "${DRYRUN}" = "1" ]; then
    echo
    echo "--- plan (dry run) ---"
    echo "ckpt        ${CKPT}"
    echo "framework   ${FRAMEWORK_NAME}   reduced_shape=${REDUCED_SHAPE}  compile=${COMPILE}/${COMPILE_MODE}  max_batch=${MAX_BATCH}"
    echo "trials/task ${NUM_TRIALS_PER_TASK}   seed ${SEED}"
    for entry in "${PLAN[@]}"; do
        read -r suite g port per_gpu my_start <<< "${entry}"
        if [ "${QUEUE}" = "1" ]; then
            printf '%-14s GPU %-2s port %-5s | shared queue, %s worker(s)/GPU\n' \
                "queue" "${g}" "${port}" "${SHARDS}"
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
    echo "episodes    ${plan_episodes} total"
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

# ---- preflight: EGL must see every GPU we are about to render on ------------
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
    echo "EGL cannot see the requested GPUs; see the message above (missing NVIDIA vendor json?)." >&2
    exit 3
fi
MUJOCO_EGL_DEVICE_ID=0 "${PY}" - 2>/dev/null <<'PY' || true
import mujoco.egl as egl
from OpenGL import GL
ctx = egl.GLContext(64, 64); ctx.make_current()
print("  renderer:", GL.glGetString(GL.GL_RENDERER).decode())
PY

SERVER_PIDS=()
CLIENT_PIDS=()
ALL_PIDS=()
cleanup() { for pid in "${ALL_PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done; }
trap cleanup EXIT

# ---- phase 1: start all servers in parallel, phase 2: wait for the ports ----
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

# ---- phase 3: shards -------------------------------------------------------
if [ "${QUEUE}" = "1" ]; then
    QUEUE_FILE="${LOG_DIR}/queue.tsv"
    COUNTER="${LOG_DIR}/queue.counter"
    LOCK="${LOG_DIR}/queue.lock"
    : > "${QUEUE_FILE}"
    for suite in "${SUITE_ARR[@]}"; do
        total=$(n_tasks "${suite}")
        for ((start = 1; start <= total; start += CHUNK)); do
            count=$(( total - start + 1 ))
            [ "${count}" -gt "${CHUNK}" ] && count=${CHUNK}
            printf '%s\t%s\t%s\n' "${suite}" "${start}" "${count}" >> "${QUEUE_FILE}"
        done
    done
    QUEUE_LEN=$(wc -l < "${QUEUE_FILE}")
    echo 0 > "${COUNTER}"
    WORKERS=$(( ${#PLAN[@]} * SHARDS ))
    echo "=== queue: ${QUEUE_LEN} chunk(s) over ${#PLAN[@]} GPU(s) x ${SHARDS} worker(s) = ${WORKERS} ==="
    for w in $(seq 0 $((WORKERS - 1))); do
        g=$(( w % ${#PLAN[@]} ))
        port=$(( BASE_PORT + g ))
        (
            # A worker must never die on a bookkeeping hiccup: with `set -e` inherited from the
            # script, a failed `cat`/`find` in the claim loop silently removes one worker for the
            # rest of the run (measured once: one of 20 chunks never ran). The client's own exit
            # status is checked explicitly below instead.
            set +e
            while :; do
                # mkdir is the mutex; a 5-minute-old lock is left over from a dead worker.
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
                out_dir="${MODEL_ROOT}/results/${suite}/${FOLDER_NAME}/queue_gpu${g}_from${start}"
                mkdir -p "${out_dir}"
                (
                    cd "${STARVLA_DIR}" && MUJOCO_EGL_DEVICE_ID="${g}" \
                        "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO/eval_files/eval_libero.py \
                        --args.pretrained-path "${CKPT}" \
                        --args.host 127.0.0.1 --args.port "${port}" \
                        --args.task-suite-name "${suite}" \
                        --args.task-start "${start}" \
                        --args.max-tasks "${count}" \
                        --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
                        --args.num-steps-wait 10 \
                        --args.seed "${SEED}" \
                        --args.unnorm-key franka \
                        --args.video-out-path "${out_dir}"
                ) >> "${LOG_DIR}/${suite}_from${start}.log" 2>&1
                client_status=$?
                rate=$(grep -o 'Total success rate: [0-9.]*' "${LOG_DIR}/${suite}_from${start}.log" 2>/dev/null | tail -1)
                echo "[worker ${w} gpu${g}] ${suite} from${start} x${count}: ${rate:-NO RESULT (exit ${client_status})}"
            done
        ) &
        CLIENT_PIDS+=($!); ALL_PIDS+=($!)
    done
else
for entry in "${PLAN[@]}"; do
    read -r suite g port per_gpu my_start <<< "${entry}"
    chunk=$(( (per_gpu + SHARDS - 1) / SHARDS ))
    for shard in $(seq 0 $((SHARDS - 1))); do
        start=$(( my_start + shard * chunk ))
        [ "${start}" -gt $(( my_start + per_gpu - 1 )) ] && break
        MASK=$(( my_start + per_gpu - start ))
        [ "${MASK}" -gt "${chunk}" ] && MASK=${chunk}
        out_dir="${MODEL_ROOT}/results/${suite}/${FOLDER_NAME}/gpu${g}_from${start}"
        mkdir -p "${out_dir}"
        (
            cd "${STARVLA_DIR}" && MUJOCO_EGL_DEVICE_ID="${g}" \
                "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO/eval_files/eval_libero.py \
                --args.pretrained-path "${CKPT}" \
                --args.host 127.0.0.1 --args.port "${port}" \
                --args.task-suite-name "${suite}" \
                --args.task-start "${start}" \
                --args.max-tasks "${MASK}" \
                --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
                --args.num-steps-wait 10 \
                --args.seed "${SEED}" \
                --args.unnorm-key franka \
                --args.video-out-path "${out_dir}"
        ) > "${LOG_DIR}/${suite}_from${start}.log" 2>&1 &
        CLIENT_PIDS+=($!); ALL_PIDS+=($!)
    done
done
fi

echo
echo "=== waiting for ${#CLIENT_PIDS[@]} client shard(s) (logs in ${LOG_DIR}) ==="
failed=0
for pid in "${CLIENT_PIDS[@]}"; do
    if ! wait "${pid}"; then failed=$((failed + 1)); fi
done
# Servers are kept alive only for their clients; stop them before summarising.
for pid in "${SERVER_PIDS[@]}"; do kill "${pid}" 2>/dev/null || true; done
ALL_PIDS=()
if [ "${failed}" -gt 0 ]; then
    echo "WARNING: ${failed} shard(s) exited non-zero; check ${LOG_DIR}" >&2
fi

echo
echo "==================== summary (${LOG_DIR}) ===================="
python3 - "${LOG_DIR}" ${SUITES} <<'PY'
import glob, os, re, sys

log_dir, suites = sys.argv[1], sys.argv[2:]
grand = [0, 0]
for suite in suites:
    ok = tot = 0
    shards = sorted(glob.glob(os.path.join(log_dir, suite + "_from*.log")))
    for path in shards:
        text = open(path, errors="replace").read()
        m_succ = re.search(r"Total successes:\s*([0-9.]+)", text)
        m_epi = re.search(r"Total episodes:\s*(\d+)", text)
        m_rate = re.search(r"Total success rate:\s*([0-9.]+)", text)
        if m_epi is None:
            lines = [l for l in text.strip().splitlines() if l.strip()]
            print(f"  !! {os.path.basename(path)} produced no result: {(lines[-1][:150] if lines else '')}")
            continue
        episodes = int(m_epi.group(1))
        if m_succ is not None:
            ok += int(round(float(m_succ.group(1))))
        elif m_rate is not None:
            ok += int(round(float(m_rate.group(1)) * episodes))
        tot += episodes
    if not tot:
        print(f"{suite:<16} NO RESULT ({len(shards)} shard log(s))")
        continue
    grand[0] += ok; grand[1] += tot
    print(f"{suite:<16} {ok}/{tot} = {ok / tot * 100:.2f}%   ({len(shards)} shard(s))")
if grand[1]:
    print(f"{'ALL':<16} {grand[0]}/{grand[1]} = {grand[0] / grand[1] * 100:.2f}%")
PY
