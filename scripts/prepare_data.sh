#!/bin/bash
# Streams and caches the training, probe and VQA data under $DATA. Needs no GPU.
#   DATA=/path/to/data bash scripts/prepare_data.sh
set -euo pipefail
: "${DATA:?set DATA to a directory for the datasets}"
CODE="$(cd "$(dirname "$0")/.." && pwd)/stepshare"
mkdir -p "$DATA"
# 2000 validation and 100k training images at 256x256, one caption each, then all captions per image
python "$CODE/prep_data.py" "$DATA/coco256_100k" 2000 100000
python "$CODE/prep_captions.py" "$DATA/coco256_100k" "$DATA/coco256_100k_5cap" 2000 100000
# probe sets (COCO Karpathy validation and test images, ImageNet-100); the COCO images are also the FID reference
python "$CODE/prep_probe.py" "$DATA/probe"
python "$CODE/prep_vqa.py" "$DATA/probe"
