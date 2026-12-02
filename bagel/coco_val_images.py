"""Writes the first N images of the COCO Karpathy validation split at their original size, with all their
captions, for bagel_grad.py: OUT/0.jpg ... OUT/{N-1}.jpg and OUT/captions.json (a list of caption lists).

Usage: python coco_val_images.py --out DIR [--n 128]
"""
import argparse
import json
import os

from datasets import load_dataset


def main(args):
    os.makedirs(args.out, exist_ok=True)
    ds = load_dataset("jxie/coco_captions", split="validation", streaming=True)
    caps, order, images = {}, [], {}
    for row in ds:
        cid = row["cocoid"]
        if cid not in caps:
            if len(order) == args.n:
                break
            order.append(cid)
            caps[cid] = []
            images[cid] = row["image"]
        caps[cid].append(row["caption"])
    for i, cid in enumerate(order):
        images[cid].convert("RGB").save(os.path.join(args.out, f"{i}.jpg"), quality=95)
    json.dump([caps[c] for c in order], open(os.path.join(args.out, "captions.json"), "w"))
    json.dump(order, open(os.path.join(args.out, "cocoids.json"), "w"))
    print(len(order), "images,", sum(len(caps[c]) for c in order), "captions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=128)
    main(p.parse_args())
    os._exit(0)  # the streaming reader's threads can abort the interpreter at exit, after the files are written
