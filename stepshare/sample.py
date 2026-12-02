"""Sample quality of saved checkpoints, and per-segment model swaps.

Usage:
  python sample.py --runs SPEC [SPEC ...] --data DATA_DIR --ref REF.npy [REF.npy ...] --out OUT.json
  python sample.py --report OUT.json [OUT.json ...]
A SPEC is RUN_DIR, or HIGH_RUN+LOW_RUN to integrate with the first model for t >= --t_switch and the second
below it, which shows how much the damage in each noise segment costs the final sample.
Euler integration of the flow ODE from t=1 to t=0 with --nfe uniform steps. --cfg lists guidance scales to run,
1 being conditional only; other scales need a run trained with --cap_drop and are named SPEC@cfgW.
Captions cycle over val_captions.json; every SPEC gets the same captions and noise. FID uses torchvision's
Inception v3 pool features against the real images in --ref, so values are
comparable within this study but not with published FID. A grid of the first samples goes next to OUT.json.
Results are written after every SPEC, and SPECs already in OUT.json are skipped.
"""
import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.utils import save_image
from transformers import AutoTokenizer

from probe import load_model
from train import encode, to_pixels

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@torch.no_grad()
def euler(high, low, x, ids, am, t_switch, nfe, cfg=1.0):
    """Integrates dx/dt = v from t=1 (x is noise) to t=0, with x_t = t*eps + (1-t)*x_0 and v = eps - x_0."""
    for k in range(nfe):
        t_val = 1 - k / nfe
        model = high if t_val >= t_switch else low
        t = torch.full((x.size(0),), t_val, device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            v = model.gen_v(x, t, ids, am).float()
            if cfg != 1:
                v_null = model.gen_v(x, t, ids, torch.zeros_like(am)).float()
                v = v_null + cfg * (v - v_null)
        x = x - model.unpatchify(v) / nfe
    return x


def fid(a, b):
    """Frechet distance between the Gaussians fitted to feature arrays a and b."""
    ma, mb = a.mean(0), b.mean(0)
    sa, sb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # tr sqrt(sa sb) is the sum of the square roots of the eigenvalues of sa sb
    eig = np.linalg.eigvals(sa @ sb).real.clip(min=0)
    return float(((ma - mb) ** 2).sum() + np.trace(sa) + np.trace(sb) - 2 * np.sqrt(eig).sum())


class Inception:
    def __init__(self, dev):
        self.net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1).to(dev).eval()
        self.net.fc = torch.nn.Identity()
        self.mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x):
        """x in [-1, 1], rounded to 8 bits first so real and generated images take the same path."""
        x = ((x.clamp(-1, 1) + 1) * 127.5).round() / 255
        x = torch.nn.functional.interpolate(x, size=299, mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std).cpu().numpy()


def run_samples(args):
    dev = torch.device("cuda")
    net = Inception(dev)
    real = []
    for path in args.ref:
        arr = np.load(path, mmap_mode="r")
        real += [net(to_pixels(arr[i:i + args.bs]).to(dev)) for i in range(0, len(arr), args.bs)]
    real = np.concatenate(real)
    perm = np.random.default_rng(0).permutation(len(real))
    floor = fid(real[perm[: len(real) // 2]], real[perm[len(real) // 2:]])
    print(f"reference: {len(real)} images, FID between its two halves {floor:.2f}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.lm)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    caps = json.load(open(os.path.join(args.data, "val_captions.json")))
    ids, am = encode(tok, [caps[i % len(caps)] for i in range(args.n)], args.max_txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for spec in args.runs:
        parts = spec.split("+")
        base = "+".join("/".join(os.path.normpath(r).split(os.sep)[-2:]) for r in parts)
        names = {w: base if w == 1 else f"{base}@cfg{w:g}" for w in args.cfg}
        if all(name in results for name in names.values()):
            continue
        high = load_model(parts[0], args.lm, dev)
        low = load_model(parts[1], args.lm, dev) if len(parts) > 1 else high
        for w, name in names.items():
            if name in results:
                continue
            g = torch.Generator(device="cpu").manual_seed(1234)
            feats, first = [], None
            for i in range(0, args.n, args.bs):
                b_ids, b_am = ids[i:i + args.bs].to(dev), am[i:i + args.bs].to(dev)
                noise = torch.randn(len(b_ids), 3, high.img, high.img, generator=g).to(dev)
                x = euler(high, low, noise, b_ids, b_am, args.t_switch, args.nfe, cfg=w)
                feats.append(net(x))
                if first is None:
                    first = x[:36].cpu()
            results[name] = {"fid": fid(np.concatenate(feats), real), "n": args.n, "nfe": args.nfe,
                             "t_switch": args.t_switch, "cfg": w, "ref_split_fid": floor}
            print(name, round(results[name]["fid"], 2), flush=True)
            json.dump(results, open(args.out, "w"), indent=1)
            grids = os.path.join(os.path.dirname(args.out), "grids")
            os.makedirs(grids, exist_ok=True)
            save_image((first.clamp(-1, 1) + 1) / 2, os.path.join(grids, name.replace("/", "_") + ".png"), nrow=6)
        del high, low
        torch.cuda.empty_cache()


def report(paths):
    results = {}
    for p in paths:
        results.update(json.load(open(p)))
    groups = defaultdict(list)
    for name, res in results.items():
        groups[re.sub(r"_s\d+", "", name)].append(res["fid"])
    print("| run | n | FID |")
    print("| --- | --- | --- |")
    for name, v in sorted(groups.items(), key=lambda kv: np.mean(kv[1])):
        print(f"| {name} | {len(v)} | {np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--data")
    p.add_argument("--ref", nargs="*", default=[])
    p.add_argument("--out")
    p.add_argument("--lm", default="Qwen/Qwen3-0.6B")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--nfe", type=int, default=50)
    p.add_argument("--cfg", type=float, nargs="+", default=[1.0])
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--max_txt", type=int, default=32)
    p.add_argument("--t_switch", type=float, default=0.5)
    p.add_argument("--report", nargs="*")
    a = p.parse_args()
    if a.report:
        report(a.report)
    else:
        run_samples(a)
