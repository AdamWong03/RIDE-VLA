#!/usr/bin/env bash
# Shared environment for scripts/opsd/*. Source it; override any variable before sourcing or in .env.
#
#   OPENPI_DIR   openpi checkout (scripts/opsd/setup.sh pins the commit)
#   OPENPI_PY    python of openpi's venv: trainer, policy server, prepare_demos
#   LIBERO_PY    python with libero + openpi_client + numpy: the actors (openpi's examples/libero venv)
#   BASE_CKPT    pi0.5 base converted to PyTorch (scripts/opsd/setup.sh --convert)
#   RUN          run root; every artifact of one experiment lives under it
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
_pre_run=${RUN:-}
if [ -f "${REPO_ROOT}/.env" ]; then
    set -a; . "${REPO_ROOT}/.env"; set +a
fi
[ -n "${_pre_run}" ] && RUN=${_pre_run}

OPENPI_DIR=${OPENPI_DIR:-${REPO_ROOT}/third_party/openpi}
OPENPI_PY=${OPENPI_PY:-${OPENPI_DIR}/.venv/bin/python}
LIBERO_PY=${LIBERO_PY:-${OPENPI_DIR}/examples/libero/.venv/bin/python}
LIBERO_DIR=${LIBERO_DIR:-${OPENPI_DIR}/third_party/libero}
BASE_CKPT=${BASE_CKPT:-${HOME}/.cache/openpi/openpi-assets/checkpoints/pi05_base_pytorch}
RUN=${RUN:-${REPO_ROOT}/runs/opsd}
GPUS=${GPUS:-8}
ACTORS_PER_GPU=${ACTORS_PER_GPU:-4}
BASE_PORT=${BASE_PORT:-8100}

export PYTHONPATH="${REPO_ROOT}:${LIBERO_DIR}:${PYTHONPATH:-}"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
