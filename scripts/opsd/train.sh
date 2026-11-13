#!/usr/bin/env bash
# torchrun wrapper for opsd.train on one node.  bash scripts/opsd/train.sh --objective sft ...
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
TRAIN_GPUS=${TRAIN_GPUS:-${GPUS}}
cd "${REPO_ROOT}"
# `--standalone` lets torchrun pick the rendezvous endpoint, which on hosts without IPv6 can stall
# on `localhost`; pin it unless the scheduler already set one.
EXTRA=()
[ -z "${MASTER_ADDR:-}" ] && EXTRA=(--master_addr 127.0.0.1)
exec "${OPENPI_PY}" -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node "${TRAIN_GPUS}" \
    ${EXTRA[@]+"${EXTRA[@]}"} -m opsd.train "$@"
