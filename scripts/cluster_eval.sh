#!/usr/bin/env bash
# Entry script for a cluster pod: one evaluation sweep of one checkpoint.
#
#   bash scripts/cluster_eval.sh CKPT OUT [cluster.py flags...]
#
#   # the reference: the released pi0.5-LIBERO weights, under the same protocol as the arms
#   bash scripts/cluster_eval.sh /nfs/ofs-llm-ssd/models/openpi/pi05_libero_jax2pt runs/eval_ref
#
#   # one arm
#   bash scripts/cluster_eval.sh runs/aefd/final_ema runs/eval_aefd_ema
#
# Defaults reproduce the protocol in docs/ECSD.md §7: `--bench both` (LIBERO-plus, then plain
# LIBERO as the published-number anchor), one policy server per card, 8 environment processes per
# card, and everything the checkpoint's own `aefd.json` says about `action_horizon`,
# `discrete_state` and `max_token_len`. Override the environment, not the flags:
#
#   GPUS, SHARDS   servers / environment processes per server (8 / 8)
#   BENCH          libero_plus | libero | both (both)
#   LIBERO_HOME    plain LIBERO checkout      (the NFS one)
#   LIBERO_PLUS    LIBERO-plus checkout       (the NFS one)
#   LIBC_ENV       conda prefix with glvnd libEGL + a new enough libstdc++
#   PYTHON         interpreter with torch, openpi and this package
#
# The results queue is resumable and refuses a mismatched `protocol.json`, so resubmitting the same
# command continues a killed sweep instead of mixing two protocols in one directory.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
NFS=/nfs/ofs-llm-ssd/user/shengrenren_i

if [ "$#" -lt 2 ]; then
    echo "usage: $0 CKPT OUT [cluster.py flags...]" >&2
    exit 2
fi
CKPT=$1
OUT=$2
shift 2

LIBERO_HOME=${LIBERO_HOME:-/nfs/ofs-llm-ssd/user/shengrenren_i/research/LIBERO}
LIBERO_PLUS=${LIBERO_PLUS:-/nfs/ofs-llm-ssd/user/shengrenren_i/research/LIBERO-plus}
LIBC_ENV=${LIBC_ENV:-$NFS/envs/bin}
PYTHON=${PYTHON:-$REPO/third_party/openpi/.venv/bin/python}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)}
GPUS=${GPUS:-1}
SHARDS=${SHARDS:-8}
BENCH=${BENCH:-both}

for required in "$CKPT/model.safetensors" "$LIBERO_PLUS/libero/libero/benchmark/task_classification.json" \
                "$LIBERO_HOME/libero/libero"; do
    [ -e "$required" ] || { echo "ERROR: $required is missing" >&2; exit 2; }
done
[ -x "$PYTHON" ] || { echo "ERROR: $PYTHON is not executable" >&2; exit 2; }

# Same fresh-pod gaps as the pair-cache builder: no writable HOME, no glvnd libEGL, no EGL vendor
# directory (the image ships only the driver's libEGL_nvidia.so.0). Both come from the NFS prefix.
export HOME=${HOME:-/tmp}
export LD_LIBRARY_PATH="$LIBC_ENV/lib:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_DIRS="$LIBC_ENV/share/glvnd/egl_vendor_nvidia.d"
export PYTHONPATH="$REPO:$REPO/third_party/openpi/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
# The two LIBERO checkouts are *not* on PYTHONPATH here: each phase child gets its own root prepended
# by `ecsd.eval.cluster.phase_env`, and a parent-level `import libero` would pick the wrong one.
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$NFS/cache/openpi}

echo "=== $(hostname) $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
echo "ckpt   $CKPT"
echo "out    $OUT  (bench $BENCH, $GPUS server(s) x $SHARDS env(s))"
echo "plus   $LIBERO_PLUS"
echo "home   $LIBERO_HOME"
echo

cd "$REPO"
exec "$PYTHON" -m ecsd.eval.cluster all \
    --ckpt "$CKPT" --out "$OUT" \
    --libero-plus "$LIBERO_PLUS" --libero-home "$LIBERO_HOME" \
    --bench "$BENCH" --gpus "$GPUS" --shards "$SHARDS" "$@"
