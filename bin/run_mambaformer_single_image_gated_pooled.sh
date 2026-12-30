#!/usr/bin/env bash
# Retain the published command name. Each model uses all 256 DINOv2 patches.
set -euo pipefail
cd "$(dirname "$0")/.."
for kind in spectrogram rp gaf mtf line; do
    "${PYTHON:-python}" -u train_mamba_single_img.py \
        --data "${DATA:-raw_data}" --results_dir "${RESULTS_DIR:-runs/paper}" \
        --gpu "${GPU:-0}" --seed "${SEED:-0}" --horizons "${HORIZONS:-15,30,45,60,75,90}" \
        --image_type "$kind" --in_len 96 --fusion_mode gated_residual \
        --dino_pool none --use_tod --lr 1e-4 --weight_decay 1e-4 --dropout 0.1 "$@"
done
