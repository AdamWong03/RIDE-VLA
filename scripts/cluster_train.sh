#!/usr/bin/env bash
# Thin wrapper around `python -m aefd.launch`; no environment prefixing is needed.
# Alias of scripts/train.sh; both are thin wrappers around `python -m aefd.launch`.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
exec "$REPO/.venv/bin/python" -m aefd.launch "$@"
