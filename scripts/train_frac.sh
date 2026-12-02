#!/usr/bin/env bash
set -euo pipefail
: "${DATASET:?Set DATASET}"
: "${HF_MODEL:?Set HF_MODEL}"
W="${FRAC_WORK_DIR:-work}/$DATASET"
S="${SELECTION_SPLIT:-validation}"
for split in train validation test; do
  python -m frac.stage1.prepare_global --dataset "$DATASET" --split "$split" --hf-model "$HF_MODEL" --output "$W/cache/global/$split" --resume
done
python -m frac.stage1.train_roi --dataset "$DATASET" --selection-split "$S" --train-global "$W/cache/global/train" --val-global "$W/cache/global/$S" --output "$W/roi_train"
for split in train validation test; do
  python -m frac.stage1.prepare_local --dataset "$DATASET" --split "$split" --global-cache "$W/cache/global/$split" --roi-checkpoint "$W/roi_train/best.pt" --output "$W/cache/local/$split" --resume
done
python -m frac.stage1.train_fusion --dataset "$DATASET" --selection-split "$S" --train-global "$W/cache/global/train" --train-local "$W/cache/local/train" --val-global "$W/cache/global/$S" --val-local "$W/cache/local/$S" --output "$W/fusion_train"
python -m frac.stage2.train --dataset "$DATASET" --train-global "$W/cache/global/train" --train-local "$W/cache/local/train" --val-global "$W/cache/global/validation" --val-local "$W/cache/local/validation" --fusion-checkpoint "$W/fusion_train/best.pt" --output "$W/residual_train"
