"""Stream COCO image-caption pairs and cache them as 256x256 uint8 arrays.

Usage: python prep_data.py OUT_DIR N_VAL N_TRAIN
One caption per image (the first one seen), so each cocoid appears once.
"""
import json
import os
import sys

import numpy as np
from datasets import load_dataset
from PIL import Image

RES = 256


def center_crop_resize(img):
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(img.resize((RES, RES), Image.BICUBIC), dtype=np.uint8)


def main():
    out, n_val, n_train = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    ds = load_dataset("jxie/coco_captions", split="train", streaming=True)
    seen = set()
    rows = []
    for ex in ds:
        if ex["cocoid"] in seen:
            continue
        seen.add(ex["cocoid"])
        rows.append((ex["image"], ex["caption"]))
        if len(rows) == n_val + n_train:
            break
    for name, part in [("val", rows[:n_val]), ("train", rows[n_val:])]:
        arr = np.lib.format.open_memmap(os.path.join(out, f"{name}.npy"), mode="w+",
                                        dtype=np.uint8, shape=(len(part), RES, RES, 3))
        for i, (img, _) in enumerate(part):
            arr[i] = center_crop_resize(img)
        arr.flush()
        with open(os.path.join(out, f"{name}_captions.json"), "w") as f:
            json.dump([c for _, c in part], f, ensure_ascii=False)
        print(name, len(part), flush=True)


if __name__ == "__main__":
    main()
