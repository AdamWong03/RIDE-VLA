#!/usr/bin/env bash
# Thin wrapper around `python -m ecsd.launch`; no environment prefixing is needed.
# Usage: bash scripts/train.sh augfm|ecsd|same_view [--config configs/machine.local.yaml] [options]
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
exec "$REPO/.venv/bin/python" -m ecsd.launch "$@"
