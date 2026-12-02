"""Collect every COCO caption per image for an existing prep_data.py cache.

Usage: python prep_captions.py REF_DIR OUT_DIR N_VAL N_TRAIN
Images keep the order prep_data.py used (first appearance of each cocoid), so OUT_DIR reuses
REF_DIR's .npy files and val captions via symlinks; only train_captions.json becomes a list of
captions per image. Aborts if the first caption of any image differs from REF_DIR's.
"""
import json
import os
import sys

from datasets import load_dataset


def main():
    ref, out, n_val, n_train = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    ds = load_dataset("jxie/coco_captions", split="train", streaming=True).select_columns(["cocoid", "caption"])
    order, caps = [], {}
    for ex in ds:
        if ex["cocoid"] not in caps:
            caps[ex["cocoid"]] = []
            order.append(ex["cocoid"])
        caps[ex["cocoid"]].append(ex["caption"])
    train = [caps[c] for c in order[n_val:n_val + n_train]]
    ref_caps = json.load(open(os.path.join(ref, "train_captions.json")))
    assert len(train) == len(ref_caps) == n_train, (len(train), len(ref_caps))
    bad = sum(t[0] != r for t, r in zip(train, ref_caps))
    assert bad == 0, f"{bad} images have a different first caption"
    os.makedirs(out, exist_ok=True)
    for name in ("train.npy", "val.npy", "val_captions.json"):
        dst = os.path.join(out, name)
        if not os.path.exists(dst):
            os.symlink(os.path.join(os.path.abspath(ref), name), dst)
    with open(os.path.join(out, "train_captions.json"), "w") as f:
        json.dump(train, f, ensure_ascii=False)
    counts = [len(t) for t in train]
    print(f"train images {len(train)}, captions {sum(counts)}, min/max per image {min(counts)}/{max(counts)}")


if __name__ == "__main__":
    main()
