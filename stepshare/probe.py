"""Layer-wise linear probes on saved checkpoints (representation-level analysis).

Usage:
  python probe.py --runs RUN_DIR [RUN_DIR ...] [--init] --data PROBE_DIR --out OUT.json
  python probe.py --report OUT.json [OUT.json ...]
For each run, loads final.pt with the architecture in its args.json, feeds the clean image alone
through the understanding path, mean-pools the image tokens at every PROBE_EVERY-th layer, and fits
one linear classifier per layer:
  coco:  80-way multi-label (BCE), metric = mAP over classes with positives in the test split
  in100: 100-way (cross-entropy), metric = top-1 accuracy
Weight decay is picked per probe on a 10% split of probe-train, then the probe is refit on all of it.
--init probes a freshly initialised model (random patch embedding + pretrained Qwen3) as reference.
Results are written after every run, and runs already in OUT.json are skipped.
"""
import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch

from model import NativeUnified
from train import to_pixels

PROBE_EVERY = 2
WDS = (1e-5, 1e-4, 1e-3)
TASKS = {"coco": "multilabel", "in100": "multiclass"}


def extract(model, x_u8, dev, bs=64):
    feats = []
    for i in range(0, len(x_u8), bs):
        x = to_pixels(x_u8[i:i + bs]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.image_features(x)
        layers = list(range(0, f.shape[1], PROBE_EVERY))
        if layers[-1] != f.shape[1] - 1:
            layers.append(f.shape[1] - 1)
        feats.append(f[:, layers].cpu())
    return torch.cat(feats), layers


def average_precision(scores, y):
    aps = []
    for c in range(y.shape[1]):
        pos = y[:, c].sum()
        if pos == 0:
            continue
        order = np.argsort(-scores[:, c])
        hits = y[order, c]
        prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        aps.append((prec * hits).sum() / pos)
    return float(np.mean(aps))


def fit(xtr, ytr, kind, wd, dev):
    n_out = ytr.shape[1] if kind == "multilabel" else int(ytr.max()) + 1
    lin = torch.nn.Linear(xtr.shape[1], n_out).to(dev)
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    loss_fn = (torch.nn.BCEWithLogitsLoss() if kind == "multilabel" else torch.nn.CrossEntropyLoss())
    target = ytr.float() if kind == "multilabel" else ytr.long()
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn(lin(xtr), target) + wd * lin.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lin


@torch.no_grad()
def score(lin, x, y, kind):
    out = lin(x)
    if kind == "multilabel":
        return average_precision(out.cpu().numpy(), y.cpu().numpy())
    return float((out.argmax(1) == y).float().mean())


def probe_layer(ftr, ytr, fte, yte, kind, dev):
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    n_val = len(ftr) // 10
    best = max(WDS, key=lambda wd: score(fit(ftr[n_val:], ytr[n_val:], kind, wd, dev), ftr[:n_val], ytr[:n_val], kind))
    return score(fit(ftr, ytr, kind, best, dev), fte, yte, kind), best


def load_model(run, lm, dev):
    if run == "init":
        torch.manual_seed(0)
        return NativeUnified(lm).to(dev).eval()
    run, _, tag = run.partition("@")  # RUN_DIR@N loads step_N.pt, RUN_DIR@ema loads ema.pt, RUN_DIR loads final.pt
    a = json.load(open(os.path.join(run, "args.json")))
    model = NativeUnified(a.get("lm", lm), route=a.get("route", "none"), t_star=a.get("t_star", 0.5),
                          route_side=a.get("route_side", "low"), route_parts=a.get("route_parts", "ffn"),
                          pred=a.get("pred", "v"), pos2d=a.get("pos2d", False), img_io=a.get("img_io", "linear"),
                          sep_patch=a.get("sep_patch", False), band=tuple(a.get("band", (0.0, 1.0))))
    ckpt = "final.pt" if not tag else "ema.pt" if tag == "ema" else f"step_{tag}.pt"
    model.load_state_dict(torch.load(os.path.join(run, ckpt), map_location="cpu"))
    return model.to(dev).eval()


def load_data(root):
    data = {}
    for task in TASKS:
        d = os.path.join(root, task)
        data[task] = [np.load(os.path.join(d, f"{s}_{k}.npy"), mmap_mode="r") for s in ("train", "test") for k in ("x", "y")]
    return data


def probe_model(model, data, dev, name):
    res = {}
    for task, kind in TASKS.items():
        xtr, ytr, xte, yte = data[task]
        ftr, layers = extract(model, xtr, dev)
        fte, _ = extract(model, xte, dev)
        ytr_t, yte_t = torch.from_numpy(np.asarray(ytr)).to(dev), torch.from_numpy(np.asarray(yte)).to(dev)
        res[task] = {}
        for j, layer in enumerate(layers):
            m, wd = probe_layer(ftr[:, j].to(dev), ytr_t, fte[:, j].to(dev), yte_t, kind, dev)
            res[task][str(layer)] = {"metric": m, "wd": wd}
        print(name, task, {k: round(v["metric"], 4) for k, v in res[task].items()}, flush=True)
    return res


def run_probes(args):
    dev = torch.device("cuda")
    data = load_data(args.data)
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    runs = (["init"] if args.init else []) + args.runs
    for run in runs:
        name = run if run == "init" else "/".join(os.path.normpath(run).split(os.sep)[-2:])
        if name in results:
            continue
        model = load_model(run, args.lm, dev)
        results[name] = probe_model(model, data, dev, name)
        json.dump(results, open(args.out, "w"), indent=1)
        del model
        torch.cuda.empty_cache()


def report(paths):
    results = {}
    for p in paths:
        results.update(json.load(open(p)))
    groups = defaultdict(list)
    for name, res in results.items():
        groups[re.sub(r"_s\d+$", "", name)].append(res)
    for task in TASKS:
        layers = sorted({int(k) for g in groups.values() for r in g for k in r[task]})
        print(f"\n## {task} ({'mAP' if TASKS[task] == 'multilabel' else 'top-1'}), mean over seeds; best layer last")
        print("| run | n | " + " | ".join(f"L{l}" for l in layers) + " | best |")
        print("| --- | --- | " + " | ".join("---" for _ in layers) + " | --- |")
        for g, rs in sorted(groups.items()):
            per = [np.mean([r[task][str(l)]["metric"] for r in rs]) for l in layers]
            best = int(np.argmax(per))
            sd = np.std([r[task][str(layers[best])]["metric"] for r in rs], ddof=1) if len(rs) > 1 else 0
            print(f"| {g} | {len(rs)} | " + " | ".join(f"{v:.3f}" for v in per)
                  + f" | L{layers[best]} {per[best]:.3f} ± {sd:.3f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--init", action="store_true")
    p.add_argument("--data")
    p.add_argument("--out")
    p.add_argument("--lm", default="Qwen/Qwen3-0.6B")
    p.add_argument("--report", nargs="*")
    a = p.parse_args()
    if a.report:
        report(a.report)
    else:
        run_probes(a)
