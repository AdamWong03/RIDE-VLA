#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init third_party/openpi
uv sync --frozen --extra data --extra eval
if [[ ! -e configs/machine.local.yaml ]]; then
    cp configs/machine.example.yaml configs/machine.local.yaml
    echo "Set the machine paths in configs/machine.local.yaml."
fi
