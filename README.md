# FRAC

FRAC is a two-stage framework for referring segmentation with a frozen Sa2VA-SAM3 backbone. Stage I combines global and local semantic candidates through adaptive weighting and acceptance gating. Stage II applies relation-aware signed logit correction with pixel, sample, and boundary modulation.

## Installation

Use Python 3.11 and the [Sa2VA](https://github.com/bytedance/Sa2VA) environment with SAM3 support.

```bash
pip install -r requirements.txt
pip install -e .
export SA2VA_REPO=/path/to/Sa2VA
export PYTHONPATH="$PWD:$SA2VA_REPO:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
```

For SFT, install the upstream Sa2VA training dependencies (including flash-attn) and `requirements-sft.txt`.

## Data

Prepare the original DRSeg release and RIS-LAD release with SAM3-I COCO RLE annotations.

```bash
python -m frac.prepare_data --dataset DRSeg --root /path/to/DRSeg
python -m frac.prepare_data --dataset RIS-LAD --root /path/to/RIS-LAD \
  --rle-root /path/to/RIS-LAD-sam3i/RIS-LAD
```

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| DRSeg | 2999 | 2000 | 5001 |
| RIS-LAD | 9712 | 1396 | 2763 |

## Backbone SFT

Convert the Sa2VA-Qwen3-VL-4B-SAM3 pretrained model using the upstream converter.

```bash
python "$SA2VA_REPO/tools/convert_to_pth.py" /path/to/pretrained-sa2va \
  --arch-type qwen --save-path /path/to/sa2va_sam3_converted.pth
cp .env.example .env
```

Set the absolute model and dataset paths in `.env`. Run the dataset-specific configuration from the FRAC repository root.

```bash
python "$SA2VA_REPO/tools/train.py" configs/sa2va_drseg_sam3.py \
  --deepspeed deepspeed_zero2 --seed 42
```

For RIS-LAD, use `configs/sa2va_rislad_sam3.py` and the corresponding data path in `.env`.

Export a checkpoint in Hugging Face format:

```bash
python -m frac.sft.export --repo "$SA2VA_REPO" \
  --config configs/sa2va_drseg_sam3.py \
  --checkpoint /path/to/export_input.pth --output /path/to/sa2va-hf
```

Use the upstream DeepSpeed checkpoint consolidation utility to generate the input PTH file.

## Train FRAC

```bash
export DATASET=DRSeg
export HF_MODEL=/path/to/sa2va-hf
bash scripts/train_frac.sh
```

The script generates global caches, trains the ROI head, generates local candidates, trains Stage I and trains Stage II.

| Setting | ROI | Stage I | Stage II |
|---|---:|---:|---:|
| Learning rate | 3e-4 | 2e-4 | 1e-4 |
| Batch size | 8 | 8 | 1 |
| Gradient accumulation | 2 | 2 | 1 |
| Epoch budget | 12 | 10 | 30 |
| Weight decay | 0.01 | 0.01 | 0.01 |
| Seed | 42 | 42 | 42 |

## Inference

```bash
python -m frac.predict \
  --hf-model "$HF_MODEL" \
  --roi-checkpoint /path/to/roi.pt \
  --fusion-checkpoint /path/to/fusion.pt \
  --residual-checkpoint /path/to/frac.pt \
  --image /path/to/image.jpg --query "The vehicle near the road" \
  --output outputs/demo
```

The output contains M0, Stage I and FRAC masks at native image resolution.

## Evaluation

```bash
python -m frac.evaluate --dataset DRSeg --split test \
  --global-cache work/DRSeg/cache/global/test \
  --local-cache work/DRSeg/cache/local/test \
  --fusion-checkpoint /path/to/fusion.pt \
  --residual-checkpoint /path/to/frac.pt \
  --output outputs/drseg
```

Evaluation saves per-sample results and aggregate metrics.

## Components

- `frac/stage1/`: ROI prediction, semantic candidates and adaptive fusion.
- `frac/stage2/`: residual correction and loss functions.
- `frac/sft/`, `configs/`: Sa2VA fine-tuning and export.
- `frac/predict.py`, `frac/evaluate.py`: inference and evaluation.

## Acknowledgements

FRAC uses [Sa2VA](https://github.com/bytedance/Sa2VA) and its SAM3 integration. Datasets and pretrained models are obtained from their respective releases.
