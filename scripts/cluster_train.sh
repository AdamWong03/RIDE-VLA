#!/usr/bin/env bash
# Entry script for a cluster pod: the machine-level environment `scripts/train.sh` expects, then
# `exec` it unchanged.
#
#   bash scripts/cluster_train.sh calibrate        # Gate C -> runs/calib/grad_share.json
#   bash scripts/cluster_train.sh aefd aefd        # distillation arm
#   bash scripts/cluster_train.sh fm   fm          # paired-FM control
#
# Everything a machine owns is a default here and an override in the environment:
#
#   ECSD_INIT        PyTorch checkpoint to start from   (default pi05_base_jax2pt)
#   ECSD_NORM_STATS  LIBERO quantile norm_stats.json    (default pi05_libero_gs/.../libero)
#   ECSD_PAIRS       the offline pair cache             (default the rebuilt pairs_v1)
#   OPENPI_DATA_HOME local PaliGemma tokenizer cache    (the pod has no network)
#   LIBC_ENV         conda prefix with a new enough libstdc++ for the venv
#   PYTHON, GPUS, STEPS, BATCH, TAG, ...                forwarded to scripts/train.sh
#
# `scripts/train.sh` owns the recipe (batch 64, 30k steps, horizon 10, FP32 master AdamW) and the
# per-rank compile caches under `ECSD_CACHE`; this file only makes a fresh pod look like the machine
# that recipe was measured on.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
NFS=/nfs/ofs-llm-ssd/user/shengrenren_i

LIBC_ENV=${LIBC_ENV:-/nfs/ofs-llm-ssd/user/shengrenren_i/envs/bin}
export HOME=${HOME:-/tmp}
export LD_LIBRARY_PATH="$LIBC_ENV/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
# The tokenizer is a file in the OpenPI data home; a pod has no outbound network to fetch it.
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$NFS/cache/openpi}
export HF_HOME=${HF_HOME:-$NFS/cache/hf_home}

export ECSD_INIT=${ECSD_INIT:-/nfs/ofs-llm-ssd/models/openpi/pi05_base_jax2pt}
export ECSD_NORM_STATS=${ECSD_NORM_STATS:-/nfs/ofs-llm-ssd/models/openpi/pi05_libero_gs/assets/physical-intelligence/libero/norm_stats.json}
export ECSD_PAIRS=${ECSD_PAIRS:-$NFS/data/libero/libero/pairs_v1}
export PYTHON=${PYTHON:-$REPO/third_party/openpi/.venv/bin/python}
# One compile-cache tree per run: two pods whose ranks share a cache directory abort with
# `UnicodeDecodeError: 'utf-32-be' ... truncated data` -- the reason `rank_cache_env.py` gives every
# rank its own subdirectory -- so two arms must not share one either.
export ECSD_CACHE=${ECSD_CACHE:-$REPO/runs/.cache/run-${1:-default}}
export GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)}
export GPUS=${GPUS:-1}

for required in "$ECSD_INIT/model.safetensors" "$ECSD_NORM_STATS" "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"; do
    [ -f "$required" ] || { echo "ERROR: $required is missing" >&2; exit 2; }
done
[ -x "$PYTHON" ] || { echo "ERROR: $PYTHON is not executable" >&2; exit 2; }
[ -d "$ECSD_PAIRS" ] || { echo "ERROR: $ECSD_PAIRS is not a directory" >&2; exit 2; }

echo "=== $(hostname) $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
echo "init    $ECSD_INIT"
echo "stats   $ECSD_NORM_STATS"
echo "pairs   $ECSD_PAIRS ($(find "$ECSD_PAIRS" -name '*.npz' | wc -l) episode(s))"
echo "ranks   $GPUS  python $PYTHON"
echo "mode    ${*:-<none>}"
echo

exec bash "$HERE/train.sh" "$@"
