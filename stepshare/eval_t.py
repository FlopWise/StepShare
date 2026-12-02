"""Generation loss (v-MSE) of saved checkpoints on a dense uniform t grid.

Usage:
  python eval_t.py --runs RUN_DIR [RUN_DIR ...] --data DATA_DIR --out OUT.json
  python eval_t.py --report OUT.json [OUT.json ...] --dense main/joint --gen main/gen
Training draws t ~ U[0,1], so the mean over this midpoint grid estimates the training objective. The grid
never lands on t* = 0.5, unlike gen_v_mse (t = 0.25, 0.5, 0.75) and gen_v_mse_t (t = 0.1 ... 0.9). Every
checkpoint sees the same images and noise, and each image keeps one noise draw across all t.
Results are written after every run, and runs already in OUT.json are skipped.
--report prints each group's recovery of the dense-to-gen gap, overall and on each side of t = 0.5.
"""
import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer

from probe import load_model
from train import encode, to_pixels

T_GRID = [(i + 0.5) / 50 for i in range(50)]


@torch.no_grad()
def v_mse_grid(model, val_x, val_ids, val_am, dev, bs=64):
    losses = [[] for _ in T_GRID]
    g = torch.Generator(device="cpu").manual_seed(4321)
    for i in range(0, len(val_x), bs):
        x = val_x[i:i + bs].to(dev)
        ids = val_ids[i:i + bs].to(dev)
        am = val_am[i:i + bs].to(dev)
        eps = torch.randn(x.shape, generator=g).to(dev)
        for j, t_val in enumerate(T_GRID):
            t = torch.full((x.size(0),), t_val, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses[j].append(model.gen_loss(x, ids, am, t=t, eps=eps).item())
    return [float(np.mean(v)) for v in losses]


def run_eval(args):
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.lm)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    val_x = to_pixels(np.load(os.path.join(args.data, "val.npy"))[: args.n_val])
    caps = json.load(open(os.path.join(args.data, "val_captions.json")))[: args.n_val]
    val_ids, val_am = encode(tok, caps, args.max_txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for run in args.runs:
        name = "/".join(os.path.normpath(run).split(os.sep)[-2:])
        if name in results:
            continue
        model = load_model(run, args.lm, dev)
        v = v_mse_grid(model, val_x, val_ids, val_am, dev)
        results[name] = {"t": T_GRID, "v_mse": v, "mean": float(np.mean(v))}
        print(name, round(results[name]["mean"], 5), flush=True)
        json.dump(results, open(args.out, "w"), indent=1)
        del model
        torch.cuda.empty_cache()


def report(paths, dense, gen):
    results = {}
    for p in paths:
        results.update(json.load(open(p)))
    groups = defaultdict(list)
    for name, res in sorted(results.items()):
        groups[re.sub(r"_s\d+$", "", name)].append(np.asarray(res["v_mse"]))
    t = np.asarray(T_GRID)
    d, g = np.mean(groups[dense], axis=0), np.mean(groups[gen], axis=0)

    def rec(v, mask):
        return (d[mask] - v[mask]).sum() / (d[mask] - g[mask]).sum() * 100

    everywhere, low, high = np.ones_like(t, dtype=bool), t < 0.5, t >= 0.5
    print("| run | n | mean v-MSE | recovery % (per seed) | recovery t<0.5 | recovery t>=0.5 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, vs in groups.items():
        means = [v.mean() for v in vs]
        recs = [rec(v, everywhere) for v in vs]
        print(f"| {name} | {len(vs)} | {np.mean(means):.4f} ± {np.std(means, ddof=1) if len(vs) > 1 else 0:.4f} | "
              f"{np.mean(recs):.1f} ± {np.std(recs, ddof=1) if len(vs) > 1 else 0:.1f} ({' '.join(f'{r:.0f}' for r in recs)}) | "
              f"{np.mean([rec(v, low) for v in vs]):.1f} | {np.mean([rec(v, high) for v in vs]):.1f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--data")
    p.add_argument("--out")
    p.add_argument("--lm", default="Qwen/Qwen3-0.6B")
    p.add_argument("--n_val", type=int, default=512)
    p.add_argument("--max_txt", type=int, default=32)
    p.add_argument("--report", nargs="*")
    p.add_argument("--dense", default="main/joint", help="report: dense group, a run name without _sSEED")
    p.add_argument("--gen", default="main/gen", help="report: generation-only group")
    a = p.parse_args()
    if a.report:
        report(a.report, a.dense, a.gen)
    else:
        run_eval(a)
