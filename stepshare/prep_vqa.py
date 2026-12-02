"""VQA v2 questions for the COCO probe images, for vqa_probe.py.

Usage: python prep_vqa.py PROBE_DIR    (writes PROBE_DIR/coco/vqa.json)
prep_probe.py saved the COCO probe images without their ids. This replays its selection (Karpathy validation and
test ids from jxie/coco_captions, images streamed from detection-datasets/coco in the same order, the same labelled
filter and the same seeded 80/20 split), checks the result against the saved pixels, and attaches the VQA v2
validation questions and their ten answers. Karpathy validation and test images are all COCO 2014 validation images,
which is the split VQA v2 annotates, so every probe image has questions. Answers are normalised as in the official
VQA evaluation (lower case, punctuation, articles, number words).
"""
import io
import json
import os
import re
import sys
import urllib.request
import zipfile

import numpy as np
from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image

from prep_data import center_crop_resize

URLS = {"questions": "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip",
        "annotations": "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip"}
NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
           "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = {"a", "an", "the"}


def normalise(a):
    a = a.lower().replace("\n", " ").replace("\t", " ").strip()
    a = re.sub(r"(?<=\d),(?=\d)", "", a)          # 1,000 -> 1000
    a = re.sub(r"(?<!\d)\.(?!\d)", "", a)          # drop full stops that are not decimal points
    a = re.sub(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$:']", " ", a)
    words = [NUMBERS.get(w, w) for w in a.split() if w not in ARTICLES]
    return " ".join(words)


def probe_ids():
    """COCO ids of the probe images in prep_probe.py's saved order, plus the image bytes for a pixel check."""
    held = set()
    for split in ("validation", "test"):
        for ex in load_dataset("jxie/coco_captions", split=split, streaming=True).select_columns(["cocoid"]):
            held.add(ex["cocoid"])
    ids, raw = [], []
    for split in ("val", "train"):
        ds = load_dataset("detection-datasets/coco", split=split, streaming=True)
        for ex in ds.cast_column("image", HFImage(decode=False)):
            if ex["image_id"] not in held:
                continue
            held.discard(ex["image_id"])
            y = np.zeros(80, np.uint8)
            y[ex["objects"]["category"]] = 1
            if y.any():
                ids.append(ex["image_id"])
                raw.append(ex["image"]["bytes"])
            if not held:
                break
        print(f"after {split}: {len(ids)} labelled, {len(held)} not found", flush=True)
        if not held:
            break
    perm = np.random.default_rng(0).permutation(len(ids))
    cut = int(0.8 * len(ids))
    return {"train": [ids[i] for i in perm[:cut]], "test": [ids[i] for i in perm[cut:]]}, \
           {"train": [raw[i] for i in perm[:cut]], "test": [raw[i] for i in perm[cut:]]}


def fetch(out):
    data = {}
    for k, url in URLS.items():
        path = os.path.join(out, os.path.basename(url))
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        with zipfile.ZipFile(path) as z:
            data[k] = json.load(z.open(z.namelist()[0]))
    return data


def main(root):
    coco = os.path.join(root, "coco")
    split_ids, raw = probe_ids()
    for split in ("train", "test"):
        saved = np.load(os.path.join(coco, f"{split}_x.npy"), mmap_mode="r")
        assert len(saved) == len(split_ids[split]), (split, len(saved), len(split_ids[split]))
        for i in np.linspace(0, len(saved) - 1, 25).astype(int):
            ok = np.array_equal(center_crop_resize(Image.open(io.BytesIO(raw[split][i]))), saved[i])
            assert ok, f"{split} image {i} does not match the saved probe pixels"
    print("ids match the saved probe images", flush=True)
    raw_dir = os.path.join(root, "vqa_raw")
    os.makedirs(raw_dir, exist_ok=True)
    vqa = fetch(raw_dir)
    questions = {q["question_id"]: q for q in vqa["questions"]["questions"]}
    by_image = {}
    for a in vqa["annotations"]["annotations"]:
        q = questions[a["question_id"]]
        by_image.setdefault(a["image_id"], []).append(
            [q["question"], [normalise(x["answer"]) for x in a["answers"]], a["answer_type"]])
    out = {}
    for split in ("train", "test"):
        rows = []
        for idx, cid in enumerate(split_ids[split]):
            for question, answers, kind in by_image.get(cid, []):
                rows.append([idx, question, answers, kind])
        out[split] = rows
        print(split, len(split_ids[split]), "images,", len(rows), "questions", flush=True)
    out["coco_ids"] = split_ids
    json.dump(out, open(os.path.join(coco, "vqa.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1])
    os._exit(0)  # the streaming reader's threads can abort the interpreter at exit, after the files are written
