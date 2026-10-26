#!/usr/bin/env bash
# Entry script for a cluster (k8s job) pod: prepares the fresh machine, then runs
# the LIBERO-plus evaluation. Give the job this path as the script to run.
#
#   bash scripts/cluster_job.sh                                       # 4 suites, GPUs 0-3
#   bash scripts/cluster_job.sh --suite libero_spatial --max-tasks 3  # smoke
#   bash scripts/cluster_job.sh --suite libero_10 --from 1794 --shard 4
#   bash scripts/cluster_job.sh --render cpu                          # llvmpipe rendering
#
# Every option is forwarded to scripts/eval_libero_plus.sh (--suite, --shard,
# --from, --max-tasks, --render; see its header). --render is also consumed here
# because it selects which EGL vendor json the pod uses.
#
# No `conda activate` is needed and this script does not touch conda: the eval
# runs the repo's uv venv through absolute paths, and both that venv and its
# CPython live on NFS. The image's conda env is only used as a source of shared
# libraries (libstdc++, ffmpeg, mesa) through LD_LIBRARY_PATH.
#
# What a fresh pod lacks, and where this script gets it (all on NFS):
#   - newer libstdc++/ffmpeg than the image: ${LIBC_ENV}/lib on LD_LIBRARY_PATH
#   - an EGL loader: the image ships libEGL_nvidia.so.0 (driver) but no glvnd
#     libEGL.so.1 and no vendor directory, so EGL comes from the NFS conda env
#     plus a vendor json kept there:
#        gpu -> share/glvnd/egl_vendor_nvidia.d/10_nvidia.json
#        cpu -> share/glvnd/egl_vendor.d/50_mesa.json (llvmpipe, ~13x slower)
#   - a writable HOME for library caches, if the entry point runs without one
#
# Checkpoint, LIBERO installs and results are already on NFS, so a new pod
# carries no state; a killed job restarts from scratch for that suite range.
set -euo pipefail

REPO=/nfs/ofs-llm-ssd/user/shengrenren_i/research/RIDE-VLA
LIBC_ENV=/nfs/ofs-llm-ssd/user/shengrenren_i/envs/bin

FWD=""
RENDER=gpu
while [ "$#" -gt 0 ]; do
    case "$1" in
        --render) RENDER=$2; shift 2 ;;
        *) FWD="${FWD} $1"; shift ;;
    esac
done

export HOME="${HOME:-/tmp}"
export LD_LIBRARY_PATH="${LIBC_ENV}/lib:${LD_LIBRARY_PATH:-}"
export PATH="${LIBC_ENV}/bin:${REPO}/.venv/bin:${PATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"

if [ "${RENDER}" = "gpu" ]; then
    export __EGL_VENDOR_LIBRARY_DIRS="${LIBC_ENV}/share/glvnd/egl_vendor_nvidia.d"
    export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
else
    export __EGL_VENDOR_LIBRARY_DIRS="${LIBC_ENV}/share/glvnd/egl_vendor.d"
    unset MUJOCO_EGL_DEVICE_ID
fi
export RENDER

echo "=== $(hostname) $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
echo "render: ${RENDER} -> $(python -c "
import mujoco.egl
from OpenGL import GL
ctx = mujoco.egl.GLContext(64, 64)
ctx.make_current()
print(GL.glGetString(GL.GL_RENDERER).decode())
" 2>/dev/null)"
echo

cd "${REPO}"
exec bash "${REPO}/scripts/eval_libero_plus.sh" ${FWD}
