"""Build labeled 256px image sets for layer-wise linear probes.

Usage: python prep_probe.py OUT_DIR
  OUT_DIR/coco:  COCO images from the Karpathy validation and test caption splits (never used in
                 training), 80-way multi-hot object labels from detection-datasets/coco.
                 Shuffled with a fixed seed, then split 80/20 into probe-train / probe-test.
  OUT_DIR/in100: ImageNet-100, 100 train images per class (probe-train) and the full
                 5000-image validation split (probe-test).
Writes {train,test}_x.npy (uint8, N x 256 x 256 x 3) and {train,test}_y.npy.
"""
import io
import os
import sys

import numpy as np
from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image

from prep_data import center_crop_resize


def decode(ex):
    return center_crop_resize(Image.open(io.BytesIO(ex["image"]["bytes"])))


def save(out, name, imgs, labels):
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, f"{name}_x.npy"), np.stack(imgs))
    np.save(os.path.join(out, f"{name}_y.npy"), np.asarray(labels))
    print(out, name, len(imgs), flush=True)


def coco(out):
    held = set()
    for split in ("validation", "test"):
        for ex in load_dataset("jxie/coco_captions", split=split, streaming=True).select_columns(["cocoid"]):
            held.add(ex["cocoid"])
    print("Karpathy val+test images:", len(held), flush=True)
    imgs, labels = [], []
    for split in ("val", "train"):
        ds = load_dataset("detection-datasets/coco", split=split, streaming=True)
        for ex in ds.cast_column("image", HFImage(decode=False)):
            if ex["image_id"] not in held:
                continue
            held.discard(ex["image_id"])
            y = np.zeros(80, np.uint8)
            y[ex["objects"]["category"]] = 1
            if y.any():
                imgs.append(decode(ex))
                labels.append(y)
            if not held:
                break
        print(f"after {split}: {len(imgs)} labeled, {len(held)} not found", flush=True)
        if not held:
            break
    perm = np.random.default_rng(0).permutation(len(imgs))
    cut = int(0.8 * len(imgs))
    save(out, "train", [imgs[i] for i in perm[:cut]], [labels[i] for i in perm[:cut]])
    save(out, "test", [imgs[i] for i in perm[cut:]], [labels[i] for i in perm[cut:]])


def in100(out, per_class=100):
    for split, cap in (("train", per_class), ("validation", None)):
        ds = load_dataset("clane9/imagenet-100", split=split, streaming=True)
        counts = np.zeros(100, int)
        imgs, labels = [], []
        for ex in ds.cast_column("image", HFImage(decode=False)):
            c = ex["label"]
            if cap is not None and counts[c] >= cap:
                if (counts >= cap).all():
                    break
                continue
            counts[c] += 1
            imgs.append(decode(ex))
            labels.append(c)
        save(out, "train" if split == "train" else "test", imgs, labels)


if __name__ == "__main__":
    in100(os.path.join(sys.argv[1], "in100"))
    coco(os.path.join(sys.argv[1], "coco"))
