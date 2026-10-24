#!/usr/bin/env bash
# LIBERO-plus zero-shot evaluation: one suite per GPU.
#
#   bash scripts/eval_libero_plus.sh                            # 4 suites, GPUs 0-3
#   bash scripts/eval_libero_plus.sh libero_goal                # one suite, GPU 0
#   MAX_TASKS=20 bash scripts/eval_libero_plus.sh libero_goal   # smoke
#
# One policy server per GPU: two servers in one container tripped the cgroup OOM
# killer here, so parallelism equals the GPU count. Suite i runs on GPU i and
# port 6694+i; each suite logs to ${MODEL_ROOT}/results/libero_plus/logs/<suite>.log
# and writes its per-perturbation JSON next to that log.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${REPO_ROOT}/.env"
    set +a
fi

ENV_PATH=${RIDEVLA_ENV:-${REPO_ROOT}/.venv}
LIBC_ENV=${LIBC_ENV:-}
STARVLA_DIR="${REPO_ROOT}/third_party/starVLA"
PY="${ENV_PATH}/bin/python"

# Upstream's LIBERO-plus client still calls the pre-refactor ModelClient API
# (policy_ckpt_path=...). Keep the pinned submodule pristine and apply the
# recorded patch once per checkout; skip when it is already applied.
CLIENT_PATCH="${REPO_ROOT}/third_party/patches/libero-plus-eval-client.patch"
if [ -f "${CLIENT_PATCH}" ] && ! git -C "${STARVLA_DIR}" apply --reverse --check "${CLIENT_PATCH}" 2>/dev/null; then
    git -C "${STARVLA_DIR}" apply "${CLIENT_PATCH}"
fi

CKPT=${CKPT:-}
LIBERO_HOME=${LIBERO_PLUS_HOME:-}
LIBERO_PYTHON=${LIBERO_PYTHON:-${ENV_PATH}/bin/python}
MAX_TASKS=${MAX_TASKS:--1}
NUM_TRIALS_PER_TASK=1
SUITES=${*:-"libero_spatial libero_object libero_goal libero_10"}

if [ -z "${CKPT}" ] || [ -z "${LIBERO_HOME}" ]; then
    echo "Set CKPT and LIBERO_PLUS_HOME in .env (see .env.example)." >&2
    exit 1
fi

export PYTHONPATH="${LIBERO_HOME}:${STARVLA_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}/libero"
export LIBERO_HOME
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# Rendering backend. cpu = mesa llvmpipe through the conda env's EGL vendor json,
# so the four GPUs stay dedicated to the four policy servers; gpu = render on the
# worker's own GPU. Measured on LIBERO scenes at 256x256, two cameras:
#   cpu ~410 ms/env step, gpu ~32 ms/env step (13x).
RENDER=${RENDER:-cpu}
if [ -n "${LIBC_ENV}" ]; then
    export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
    export PATH="${LIBC_ENV}/bin:${PATH}"
    if [ "${RENDER}" = "cpu" ]; then
        # The conda env's glvnd dir holds only mesa's vendor json -> llvmpipe.
        export __EGL_VENDOR_LIBRARY_DIRS="${LIBC_ENV}/share/glvnd/egl_vendor.d"
    fi
fi
export DS_ACCELERATOR=cuda

# Start servers from the repo root: the checkpoint config keeps the
# paraphrase bank as a repo-relative path.
cd "${REPO_ROOT}"

MODEL_ROOT=$(echo "${CKPT}" | awk -F'/checkpoints/' '{print $1}')
FOLDER_NAME=$(echo "${CKPT}" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
LOG_DIR="${MODEL_ROOT}/results/libero_plus/logs"
mkdir -p "${LOG_DIR}"

run_suite() {
    local suite=$1 gpu=$2 port=$3
    local out_dir="${MODEL_ROOT}/results/libero_plus/${suite}/${FOLDER_NAME}"
    mkdir -p "${out_dir}"

    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -m ride_vla.serve \
        --ckpt_path "${CKPT}" --port "${port}" --use_bf16 &
    local server=$!
    for _ in $(seq 1 900); do
        if (echo > "/dev/tcp/127.0.0.1/${port}") 2>/dev/null; then break; fi
        sleep 2
    done

    local render_env=()
    if [ "${RENDER}" = "gpu" ]; then
        render_env=(MUJOCO_EGL_DEVICE_ID="${gpu}")
    fi
    ( cd "${STARVLA_DIR}" && env "${render_env[@]}" \
        "${LIBERO_PYTHON}" ./examples/simBenchmarks/LIBERO-plus/eval_files/eval_libero.py \
        --args.pretrained-path "${CKPT}" \
        --args.host 127.0.0.1 \
        --args.port "${port}" \
        --args.task-suite-name "${suite}" \
        --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
        --args.max-tasks "${MAX_TASKS}" \
        --args.video-out-path "${out_dir}" \
        --args.log-path "${LOG_DIR}" )
    kill "${server}" 2>/dev/null || true
}

gpu=0
for suite in ${SUITES}; do
    echo "=== ${suite}: GPU ${gpu}, port $((6694 + gpu)), log ${LOG_DIR}/${suite}.log ==="
    run_suite "${suite}" "${gpu}" "$((6694 + gpu))" > "${LOG_DIR}/${suite}.log" 2>&1 &
    gpu=$((gpu + 1))
done

wait || true  # collect every suite's result before printing the summary

echo
echo "==================== summary ===================="
for suite in ${SUITES}; do
    printf '%-16s ' "${suite}"
    grep -h "Total success rate" "${LOG_DIR}/${suite}.log" || echo "no result (see ${LOG_DIR}/${suite}.log)"
done
