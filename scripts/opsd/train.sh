#!/usr/bin/env bash
# torchrun wrapper for opsd.train on one node.  bash scripts/opsd/train.sh --objective sft ...
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
TRAIN_GPUS=${TRAIN_GPUS:-${GPUS}}
cd "${REPO_ROOT}"
exec "${OPENPI_PY}" -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node "${TRAIN_GPUS}" \
    -m opsd.train "$@"
