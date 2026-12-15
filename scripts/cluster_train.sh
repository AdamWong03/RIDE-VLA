#!/usr/bin/env bash
# Thin wrapper around `python -m ecsd.launch`; no environment prefixing is needed.
# Alias of scripts/train.sh; both are thin wrappers around `python -m ecsd.launch`.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
exec "$REPO/.venv/bin/python" -m ecsd.launch "$@"
