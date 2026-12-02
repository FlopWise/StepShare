"""Noise-band diagnostics on saved dense checkpoints, no training.

Usage:
  python diag.py --runs RUN_DIR [RUN_DIR ...] --data DATA_DIR --out OUT.json [--k 16]
For each run, on every third layer and the patch embedding:
  - the generation gradient in each noise band and the understanding gradient, estimated twice from separate
    batches, so an inner product <g_i^A, g_j^B> carries no shared sampling noise. Within a band, t is drawn as the
    run's training drew it. A norm of 0 means the two estimates disagreed: the band's signal is below the noise;
  - each band's share of the training gradient: its norm times the chance the training distribution draws it;
  - linear CKA between understanding-path image features and generation-path image features at each t.
Results are written after every run, and runs already in OUT.json are skipped.
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoTokenizer

from model import gen_mask, sinusoidal
from probe import load_model
from train import encode, to_pixels

BANDS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0))
CKA_T = (0.1, 0.3, 0.5, 0.7, 0.9)
CKA_LAYERS = (4, 14, 28)


def draw_t(a, rng, n):
    """t as training draws it for this run."""
    if a.get("t_dist", "uniform") == "logit_normal":
        u = 1 / (1 + np.exp(-(a.get("t_mu", 0.8) + a.get("t_sigma", 0.8) * rng.standard_normal(n))))
    else:
        u = rng.random(n)
    s = a.get("t_shift", 1.0)
    u = s * u / (1 + (s - 1) * u)
    return a.get("t_min", 0.0) + (a.get("t_max", 1.0) - a.get("t_min", 0.0)) * u


def band_pool(a, n=2000000):
    """Chance that training draws each band, and a pool of training's own t values inside each band."""
    t = draw_t(a, np.random.default_rng(0), n)
    pools = [t[(t >= lo) & (t < hi)] for lo, hi in BANDS]
    return [len(p) / n for p in pools], pools


def selected(model):
    """Every third layer and the patch embedding: enough to compare directions, small enough to hold in memory."""
    keep = {f"lm.model.layers.{i}." for i in range(0, len(model.lm.model.layers), 3)}
    return [(n, p) for n, p in model.named_parameters() if n.startswith("patch_in") or any(n.startswith(k) for k in keep)]


def grad_vec(model, params, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for _, p in params]).float().cpu()


def estimate(model, params, x, ids, am, k, bs, dev, seed, pools):
    """One gradient per task, averaged over k batches. Each band draws t as training does within that band."""
    g = np.random.default_rng(seed)
    out = {}
    for name in ["und"] + [f"b{i}" for i in range(len(BANDS)) if len(pools[i])]:
        acc = None
        for _ in range(k):
            idx = np.sort(g.choice(len(x), bs, replace=False))
            xb, ib, ab = x[idx].to(dev), ids[idx].to(dev), am[idx].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if name == "und":
                    s, n = model.und_loss(xb, ib, ab)
                    loss = s / n
                else:
                    t = torch.from_numpy(g.choice(pools[int(name[1:])], bs)).float().to(dev)
                    loss = model.gen_loss(xb, ib, ab, t=t)
            v = grad_vec(model, params, loss)
            acc = v if acc is None else acc + v
        out[name] = acc / k
    return out


@torch.no_grad()
def gen_features(model, x, ids, am, t_val):
    """Generation-path image features at noise level t_val, (B, n_layers + 1, d), mean over patches."""
    B, T = ids.shape
    t = torch.full((B,), t_val, device=x.device)
    eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(0)).to(x.device)
    tt = t.view(B, 1, 1, 1)
    xt = tt * eps + (1 - tt) * x
    img = model.embed_img(xt, gen=True) + model.t_mlp(sinusoidal(t))[:, None]
    inp = torch.cat([model.embed_txt(ids), img], dim=1)
    model.set_route(None)
    mask = gen_mask(B, model.N, T, am.bool(), x.device, inp.dtype)
    hs = model.lm.model(inputs_embeds=inp, attention_mask=mask, output_hidden_states=True).hidden_states
    return torch.stack([h[:, T:].float().mean(dim=1) for h in hs], dim=1)


def linear_cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float((a.T @ b).norm() ** 2 / ((a.T @ a).norm() * (b.T @ b).norm()))


@torch.no_grad()
def overlap(model, x, ids, am, dev, bs=32):
    und, gen = [], {t: [] for t in CKA_T}
    for i in range(0, len(x), bs):
        xb, ib, ab = x[i:i + bs].to(dev), ids[i:i + bs].to(dev), am[i:i + bs].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            und.append(model.image_features(xb).cpu())
            for t in CKA_T:
                gen[t].append(gen_features(model, xb, ib, ab, t).cpu())
    und = torch.cat(und).double()
    return {str(l): {str(t): linear_cka(und[:, l], torch.cat(gen[t]).double()[:, l]) for t in CKA_T} for l in CKA_LAYERS}


def main(args):
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.lm)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    x = to_pixels(np.load(os.path.join(args.data, "val.npy"))[: args.n_val])
    caps = json.load(open(os.path.join(args.data, "val_captions.json")))[: args.n_val]
    ids, am = encode(tok, caps, args.max_txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for run in args.runs:
        name = "/".join(os.path.normpath(run).split(os.sep)[-2:])
        if name in results:
            continue
        a = json.load(open(os.path.join(run.partition("@")[0], "args.json")))
        model = load_model(run, args.lm, dev)
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        params = selected(model)
        mass, pools = band_pool(a)
        ga = estimate(model, params, x, ids, am, args.k, args.bs, dev, 1, pools)
        gb = estimate(model, params, x, ids, am, args.k, args.bs, dev, 2, pools)
        keys = list(ga)
        # norms from the cross estimate, so sampling noise does not inflate them
        ip = {i: {j: float(ga[i] @ gb[j] + ga[j] @ gb[i]) / 2 for j in keys} for i in keys}
        norm = {i: float(np.sqrt(max(ip[i][i], 0.0))) for i in keys}
        cos = {i: {j: ip[i][j] / max(norm[i] * norm[j], 1e-12) for j in keys} for i in keys}
        model.eval()
        results[name] = {"bands": BANDS, "mass": mass, "ip": ip, "norm": norm, "cos": cos,
                         "raw_norm": {i: float(ga[i].norm()) for i in keys},
                         "share": [mass[i] * norm.get(f"b{i}", 0.0) for i in range(len(BANDS))],
                         "cka": overlap(model, x[:args.n_cka], ids[:args.n_cka], am[:args.n_cka], dev)}
        print(name, "mass", np.round(mass, 3), "norm", {k: round(v, 3) for k, v in norm.items()}, flush=True)
        json.dump(results, open(args.out, "w"), indent=1)
        del model, ga, gb
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lm", default="Qwen/Qwen3-0.6B")
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--n_val", type=int, default=512)
    p.add_argument("--n_cka", type=int, default=512)
    p.add_argument("--max_txt", type=int, default=32)
    main(p.parse_args())
