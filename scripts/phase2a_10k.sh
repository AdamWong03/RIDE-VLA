#!/usr/bin/env bash
# Run one arm inside an allocated 8-GPU job. Preview by default.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    echo "Usage: bash scripts/phase2a_10k.sh {C|D|E} [--dry-run|--run]" >&2
    exit 2
}
(( $# == 1 || $# == 2 )) || usage
case "$1" in
    C) arm=paired_fm_v3;  lam=0.00 ;;
    D) arm=paired_mse_v3; lam=0.10 ;;
    E) arm=paired_msd_v3; lam=0.10 ;;
    *) usage ;;
esac

cache="${DATA_ROOT:?Set DATA_ROOT to the absolute dataset root}/pairs_camera_v3_min10"
axes='{"camera":0.45,"sensor":0.20,"photometric":0.15,"language":0.20}'
# Initial axes_v3 settings for the pilot, with no tuning on benchmark outcomes.
photo='{"brightness":[0.5,1.5],"contrast":[0.45,1.55],"saturation":[0.35,1.65],"gamma":[0.7,1.4]}'
mode=()
case "${2---dry-run}" in
    --dry-run) mode=(--dry-run) ;;
    --run)
        expected=fe5f6b6bf99d4d9697e029a9c5e2d6d6b1dd128ae044d7f204d857002f1148e3
        actual=$(sha256sum "$cache/train.json")
        if [[ "${actual%% *}" != "$expected" ]]; then
            echo "Training manifest SHA-256 differs from Phase 1: $actual" >&2
            exit 1
        fi
        .venv/bin/python -c 'import cv2'
        ;;
    *) usage ;;
esac

exec bash scripts/cluster_train.sh "$arm" \
    --data "$cache/train" --tag _phase2a_10k_s42 \
    --pair-axes --axis-probs "$axes" --photometric-params "$photo" \
    --perturbed-fm-weight 1.0 --sensor-aug-prob 0.0 \
    --gpus 8 --steps 10000 --seed 42 --batch 64 --accum 3 \
    --warmup 1000 --lr 5e-5 --min-lr 5e-6 \
    --sd-start 0 --sd-ramp 500 --sd-lambda "$lam" "${mode[@]}"
