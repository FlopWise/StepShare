"""Caption retrieval: a discriminative understanding test that caption NLL alone does not give.

Usage:
  python retrieval.py --runs RUN_DIR [RUN_DIR ...] --data DATA_DIR --out OUT.json [--n 500 --k 100]
For each of n validation images, the model scores its own caption and k - 1 captions of other images by mean token
NLL given the image; recall@1 and @5 count how often the true caption ranks first or in the top five. Every run sees
the same images and distractors. Results are written after every run, and runs already in OUT.json are skipped.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from model import und_mask
from probe import load_model
from train import encode, to_pixels


@torch.no_grad()
def caption_nll(model, x, ids, am):
    """Mean NLL of each caption given its image, (B,)."""
    B, T = ids.shape
    model.set_route(model.image_route(B, T - 1, x.device) if model.route == "modal" else None)
    inp = torch.cat([model.embed_img(x), model.embed_txt(ids[:, :-1])], dim=1)
    mask = und_mask(B, model.N, T, am[:, :-1].bool(), x.device, inp.dtype)
    h = model.lm.model(inputs_embeds=inp, attention_mask=mask).last_hidden_state[:, model.N - 1:]
    logits = model.lm.lm_head(h).float()
    labels = ids.masked_fill(am == 0, -100)
    nll = nn.functional.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
    return nll.sum(1) / (labels != -100).sum(1)


def main(args):
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.lm)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    imgs = np.load(os.path.join(args.data, "val.npy"))[: args.n]
    caps = json.load(open(os.path.join(args.data, "val_captions.json")))[: args.n]
    ids, am = encode(tok, caps, args.max_txt)
    rng = np.random.default_rng(0)
    cands = [np.concatenate([[i], rng.choice(np.delete(np.arange(args.n), i), args.k - 1, replace=False)]) for i in range(args.n)]
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for run in args.runs:
        name = "/".join(os.path.normpath(run).split(os.sep)[-2:])
        if name in results:
            continue
        model = load_model(run, args.lm, dev)
        ranks = []
        for i in range(args.n):
            c = cands[i]
            x = to_pixels(imgs[i:i + 1]).to(dev).expand(len(c), -1, -1, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = caption_nll(model, x, ids[c].to(dev), am[c].to(dev))
            ranks.append(int((s < s[0]).sum()))
        ranks = np.array(ranks)
        results[name] = {"r1": float((ranks == 0).mean()), "r5": float((ranks < 5).mean()), "n": args.n, "k": args.k}
        print(name, results[name], flush=True)
        json.dump(results, open(args.out, "w"), indent=1)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lm", default="Qwen/Qwen3-0.6B")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--max_txt", type=int, default=32)
    main(p.parse_args())
