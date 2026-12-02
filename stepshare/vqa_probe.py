"""Question-conditioned linear probes (VQA v2) on saved checkpoints.

Usage:
  python vqa_probe.py --runs RUN_DIR [RUN_DIR ...] [--blind] --data PROBE_DIR --out OUT.json
  python vqa_probe.py --report OUT.json [OUT.json ...]
Each COCO probe image goes through the understanding path with one of its VQA v2 questions (prep_vqa.py): image
tokens attend to each other, question tokens are causal and attend to the image, as in caption training. The
feature is the hidden state of the last question token at every fourth layer. A linear classifier over the 1000
most frequent training answers is fitted with sigmoid cross-entropy on soft VQA scores (min(#annotators / 3, 1)),
with weight decay chosen on a held-out tenth of the training questions, and scored on the probe's test images by
the VQA score of its top answer. Probe images and splits are those of the COCO linear probe (prep_probe.py).
--blind replaces every image by a mid-grey one, which gives the score reachable from the question alone.
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer

from model import und_mask
from probe import WDS, fit, load_model
from train import encode, to_pixels

LAYERS = (4, 8, 12, 16, 20, 24, 28)
N_ANSWERS = 1000


def load_data(root, max_q):
    d = os.path.join(root, "coco")
    vqa = json.load(open(os.path.join(d, "vqa.json")))
    x = {s: np.load(os.path.join(d, f"{s}_x.npy"), mmap_mode="r") for s in ("train", "test")}
    counts = Counter(a for _, _, answers, _ in vqa["train"] for a in answers)
    vocab = [a for a, _ in counts.most_common(N_ANSWERS)]
    index = {a: i for i, a in enumerate(vocab)}
    data = {}
    for s in ("train", "test"):
        rows = vqa[s][:max_q] if max_q else vqa[s]
        y = np.zeros((len(rows), N_ANSWERS), np.float32)
        for r, (_, _, answers, _) in enumerate(rows):
            for a, c in Counter(answers).items():
                if a in index:
                    y[r, index[a]] = min(c / 3, 1.0)
        data[s] = {"img": np.array([r[0] for r in rows]), "q": [r[1] for r in rows], "y": y,
                   "type": [r[3] for r in rows]}
    return x, data


@torch.no_grad()
def features(model, tok, x, rows, dev, blind, bs=128, max_txt=24):
    out = []
    for i in range(0, len(rows["q"]), bs):
        imgs = x[rows["img"][i:i + bs]]
        if blind:
            imgs = np.full_like(imgs, 128)
        px = to_pixels(imgs).to(dev)
        ids, am = encode(tok, rows["q"][i:i + bs], max_txt)
        ids, am = ids.to(dev), am.to(dev)
        B, T = ids.shape
        model.set_route(model.image_route(B, T, dev) if model.route == "modal" else None)
        inp = torch.cat([model.embed_img(px), model.embed_txt(ids)], dim=1)
        mask = und_mask(B, model.N, T + 1, am.bool(), dev, inp.dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model.lm.model(inputs_embeds=inp, attention_mask=mask, output_hidden_states=True).hidden_states
        last = model.N + am.sum(1) - 1  # position of the last question token
        rng = torch.arange(B, device=dev)
        out.append(torch.stack([hs[l][rng, last].float() for l in LAYERS], dim=1).cpu())
    return torch.cat(out)


def vqa_score(lin, x, y):
    with torch.no_grad():
        pred = lin(x).argmax(1)
    return float(y[torch.arange(len(y), device=y.device), pred].mean())


def probe(ftr, ytr, fte, yte, dev):
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    n_val = len(ftr) // 10
    best = max(WDS, key=lambda wd: vqa_score(fit(ftr[n_val:], ytr[n_val:], "multilabel", wd, dev), ftr[:n_val], ytr[:n_val]))
    return vqa_score(fit(ftr, ytr, "multilabel", best, dev), fte, yte), best


def run(args):
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.lm)
    x, data = load_data(args.data, args.max_q)
    ytr, yte = (torch.from_numpy(data[s]["y"]).to(dev) for s in ("train", "test"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for run_dir in args.runs:
        name = "/".join(os.path.normpath(run_dir).split(os.sep)[-2:]) + ("@blind" if args.blind else "")
        if name in results:
            continue
        model = load_model(run_dir, args.lm, dev)
        ftr = features(model, tok, x["train"], data["train"], dev, args.blind)
        fte = features(model, tok, x["test"], data["test"], dev, args.blind)
        res = {}
        for j, layer in enumerate(LAYERS):
            m, wd = probe(ftr[:, j].to(dev), ytr, fte[:, j].to(dev), yte, dev)
            res[str(layer)] = {"metric": m, "wd": wd}
        results[name] = {"vqa": res, "n_train": len(ftr), "n_test": len(fte)}
        print(name, {k: round(v["metric"], 4) for k, v in res.items()}, flush=True)
        json.dump(results, open(args.out, "w"), indent=1)
        del model
        torch.cuda.empty_cache()


def report(paths):
    results = {}
    for p in paths:
        results.update(json.load(open(p)))
    groups = defaultdict(list)
    for name, r in results.items():
        groups[re.sub(r"_s\d+(?=@|$)", "", name)].append(r["vqa"])
    for g, rs in sorted(groups.items()):
        print(f"{g:32s} n={len(rs)} " + " ".join(f"L{l}:{100 * np.mean([r[str(l)]['metric'] for r in rs]):.1f}" for l in LAYERS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--data")
    p.add_argument("--out")
    p.add_argument("--lm", default="Qwen/Qwen3-0.6B")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--max_q", type=int, default=0, help="first N questions of each split, for a smoke test")
    p.add_argument("--report", nargs="*")
    a = p.parse_args()
    report(a.report) if a.report else run(a)
