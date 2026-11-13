#!/usr/bin/env bash
# Shared environment for scripts/opsd/*. Source it; override anything in the environment,
# in .env (gitignored), or per command:  GPUS=2 ARM=opsd bash scripts/opsd/run_pipeline.sh
#
#   OPENPI_DIR    pinned openpi submodule (git submodule update --init third_party/openpi)
#   OPENPI_PY     python of openpi's venv: trainer, policy server, prepare_demos
#   LIBERO_DIR    a LIBERO checkout (required by the actors; see .env.example)
#   LIBERO_PY     python for the actors: needs libero + numpy (openpi_client comes from
#                 openpi's source tree via PYTHONPATH, unless it is installed in that env)
#   BASE_CKPT     pi05_base as openpi PyTorch weights (scripts/opsd/setup.sh --convert)
#   RUN           run root; every artifact of one experiment lives under it
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
_pre_run=${RUN:-}
if [ -f "${REPO_ROOT}/.env" ]; then
    # .env is machine configuration, not policy: a variable already in the environment wins, so
    # `GPUS=2 bash scripts/opsd/run_pipeline.sh` still means two GPUs.
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in ''|'#'*) continue ;; esac
        key=${line%%=*}; value=${line#*=}
        case "$key" in *[!A-Za-z0-9_]*) continue ;; esac
        if [ -z "${!key:-}" ]; then export "$key=$value"; fi
    done < "${REPO_ROOT}/.env"
fi
[ -n "${_pre_run}" ] && RUN=${_pre_run}

# python buffers stdout when it is not a tty, so a run's progress lines arrive in 4 KB lumps or not
# at all until it finishes; NCCL's INFO level then drowns everything that does arrive
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

# ---- offscreen rendering for LIBERO's MuJoCo cameras
# The training image ships the driver's libEGL_nvidia.so.0 but neither a glvnd libEGL.so.1 nor a
# vendor directory, so both have to come from somewhere else. `.env` names where
# (EGL_SOURCE_LIB = a lib dir with libEGL.so.1, EGL_VENDOR_DIR = a dir whose JSON points EGL at the
# driver). Only those three loader libraries go on LD_LIBRARY_PATH: adding a whole environment
# there would also shadow libstdc++ for torch.
if [ -n "${EGL_SOURCE_LIB:-}" ] && [ -d "${EGL_SOURCE_LIB}" ]; then
    _egl=${TMPDIR:-/tmp}/egl_libs
    mkdir -p "${_egl}"
    for _lib in libEGL.so.1 libGLdispatch.so.0 libGLX.so.0; do
        [ -e "${EGL_SOURCE_LIB}/${_lib}" ] && ln -sfn "${EGL_SOURCE_LIB}/${_lib}" "${_egl}/${_lib}"
    done
    export LD_LIBRARY_PATH="${_egl}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    unset _egl _lib
fi
if [ -n "${EGL_VENDOR_DIR:-}" ] && [ -d "${EGL_VENDOR_DIR}" ]; then
    export __EGL_VENDOR_LIBRARY_DIRS="${EGL_VENDOR_DIR}"
    unset __EGL_VENDOR_LIBRARY_FILENAMES
fi
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}

OPENPI_DIR=${OPENPI_DIR:-${REPO_ROOT}/third_party/openpi}
OPENPI_PY=${OPENPI_PY:-${OPENPI_DIR}/.venv/bin/python}
LIBERO_DIR=${LIBERO_DIR:-}
LIBERO_PY=${LIBERO_PY:-${OPENPI_DIR}/examples/libero/.venv/bin/python}
LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-${LIBERO_DIR}/libero}
OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-${HOME}/.cache/openpi}
BASE_CKPT=${BASE_CKPT:-${OPENPI_DATA_HOME}/openpi-assets/checkpoints/pi05_base_pytorch}
DEMO_REPO=${DEMO_REPO:-physical-intelligence/libero}
RUN=${RUN:-${REPO_ROOT}/runs/opsd}
GPUS=${GPUS:-8}
ACTORS_PER_GPU=${ACTORS_PER_GPU:-4}
TRAIN_GPUS=${TRAIN_GPUS:-${GPUS}}
BASE_PORT=${BASE_PORT:-8100}

require_libero() {
    if [ -z "${LIBERO_DIR}" ] || [ ! -d "${LIBERO_DIR}/libero" ]; then
        echo "LIBERO_DIR must point at a LIBERO checkout (contains libero/); cp .env.example .env" >&2
        exit 2
    fi
    # One check now beats 32 identical tracebacks in the actor logs later: without an EGL loader
    # every actor dies in its first `import mujoco.egl`.
    if ! "${LIBERO_PY}" -c "import mujoco.egl" >/dev/null 2>&1; then
        echo "MuJoCo cannot load EGL with this environment: set EGL_SOURCE_LIB (a lib dir with\
 libEGL.so.1) and EGL_VENDOR_DIR (the JSON directory that points EGL at libEGL_nvidia.so.0) in .env."\
 " See the 'offscreen rendering' block in scripts/opsd/common.sh." >&2
        exit 2
    fi
}

export LIBERO_CONFIG_PATH
export PYTHONPATH="${REPO_ROOT}:${LIBERO_DIR}:${OPENPI_DIR}/packages/openpi-client/src:${PYTHONPATH:-}"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
