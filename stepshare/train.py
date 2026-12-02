"""Understanding-only, generation-only, or joint training of the native unified model.

Usage:
  python train.py --arm joint --data DATA_DIR --out OUT_DIR --steps 2000
Logs one JSON line per eval to OUT_DIR/metrics.jsonl.
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from model import NativeUnified
from adam_probe import UpdateProbe
from balance import depth_ratio_scales, make_task_opts


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["und", "gen", "joint"], required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lm", default="Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max_txt", type=int, default=32)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--n_val", type=int, default=256)
    p.add_argument("--eval_bs", type=int, default=64, help="32 lets a joint arm evaluate on a 24 GB card")
    p.add_argument("--und_weight", type=float, default=1.0, help="joint: und gradient scale in the sum, before clipping")
    p.add_argument("--und_weight_shallow", type=float, default=None,
                   help="joint: und gradient scale for the patch embedding and the lower half of the layers; default --und_weight")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grad_ckpt", action="store_true", help="activation checkpointing (same math, less memory)")
    p.add_argument("--clip_mode", choices=["global", "per_loss", "normalize", "depth_ratio", "none"], default="global",
                   help="global: clip the summed gradient to 1.0; per_loss: clip each loss's gradient to 1.0, then sum; "
                        "normalize: scale each loss's gradient to norm 1, sum, then clip the sum to 1.0; "
                        "depth_ratio (ratio-target variant, balance.py): per depth group scale und to rho * |gen|, sum, clip to 1.0")
    p.add_argument("--rho_shallow", type=float, default=1.0, help="depth_ratio: target |und| / |gen| in the shallow half")
    p.add_argument("--rho_deep", type=float, default=1.0, help="depth_ratio: target |und| / |gen| in all other parameters")
    p.add_argument("--gen_lr_shallow", type=float, default=1.0,
                   help="split_adam (StepShare-Adam, balance.py): generation learning-rate factor on the shallow half")
    p.add_argument("--adam_probe", type=int, default=0,
                   help="joint: every N steps, split the AdamW step into each task's part (adam_probe.py) and log it; "
                        "gen: log the whole step as the generation part")
    p.add_argument("--split_adam", action="store_true",
                   help="joint: one AdamW per loss, so each task's update is normalised by its own statistics")
    p.add_argument("--no_save", action="store_true", help="skip saving final.pt")
    p.add_argument("--save_every", type=int, default=0, help="also save step_N.pt every N steps; load one as RUN_DIR@N")
    p.add_argument("--t_min", type=float, default=0.0, help="training gen loss samples t ~ U[t_min, t_max]")
    p.add_argument("--t_max", type=float, default=1.0)
    p.add_argument("--t_shift", type=float, default=1.0,
                   help="training t = shift_t(u, s), u ~ U[0,1]; s > 1 favours high noise, s < 1 low noise")
    p.add_argument("--t_dist", choices=["uniform", "logit_normal"], default="uniform", help="distribution of u above")
    p.add_argument("--t_mu", type=float, default=0.8,
                   help="logit_normal: mean of logit(u). Here t=1 is noise, so the papers' mu = -0.8 is +0.8")
    p.add_argument("--t_sigma", type=float, default=0.8)
    p.add_argument("--pred", choices=["v", "x"], default="v", help="generation head output; the loss is on v either way")
    p.add_argument("--pos2d", action="store_true", help="add a fixed 2D position embedding to image tokens")
    p.add_argument("--img_io", choices=["linear", "conv"], default="linear", help="conv: two convolutions in, an MLP out")
    p.add_argument("--cap_drop", type=float, default=0.0, help="generation only: caption dropout, needed for CFG")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay; if set, also saves ema.pt, loaded as RUN_DIR@ema")
    p.add_argument("--route", choices=["none", "task", "ng", "modal", "band"], default="none",
                   help="none = dense; task = all gen image tokens use a separate FFN; ng = only t < t_star; "
                        "modal = image tokens of both tasks use the copies; band = only t in --band")
    p.add_argument("--band", type=float, nargs=2, default=[0.0, 1.0], help="route=band: noise range [lo, hi) using the copies")
    p.add_argument("--route_init", choices=["copy", "scratch"], default="copy", help="how the gen copies start")
    p.add_argument("--sep_patch", action="store_true", help="the generation path gets its own patch embedding")
    p.add_argument("--t_star", type=float, default=0.5)
    p.add_argument("--route_side", choices=["low", "high"], default="low", help="ng control: high routes t >= t_star")
    p.add_argument("--route_parts", choices=["ffn", "attn", "all"], default="ffn",
                   help="which sublayers get a gen copy; all = full mixture-of-transformers")
    return p.parse_args()


T_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def shift_t(u, s):
    """Timestep shift u -> s*u / (1 + (s-1)*u); s = 1 leaves u unchanged, s and 1/s mirror each other around t = 0.5."""
    return s * u / (1 + (s - 1) * u)


def sample_u(n, args, dev):
    if args.t_dist == "logit_normal":
        return torch.sigmoid(args.t_mu + args.t_sigma * torch.randn(n, device=dev))
    return torch.rand(n, device=dev)


@torch.no_grad()
def ema_update(ema, model, decay):
    for k, v in model.state_dict().items():
        ema[k].lerp_(v, 1 - decay)


def encode(tok, captions, max_txt):
    enc = tok(captions, padding="max_length", truncation=True, max_length=max_txt, return_tensors="pt")
    return enc.input_ids, enc.attention_mask


def to_pixels(arr):
    x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1.0


@torch.no_grad()
def evaluate(model, val_x, val_ids, val_am, dev, per_t=True, bs=64):
    model.eval()
    nll_sum, n_tok, gen_losses = 0.0, 0, []
    per_t_losses = {t_val: [] for t_val in T_GRID}
    g = torch.Generator(device="cpu").manual_seed(1234)
    # separate generator so gen_v_mse stays comparable with runs made before the per-t profile existed
    g_t = torch.Generator(device="cpu").manual_seed(5678)
    for i in range(0, len(val_x), bs):
        x = val_x[i:i + bs].to(dev)
        ids = val_ids[i:i + bs].to(dev)
        am = val_am[i:i + bs].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, n = model.und_loss(x, ids, am)
            nll_sum += s.item()
            n_tok += n.item()
            for t_val in (0.25, 0.5, 0.75):
                t = torch.full((x.size(0),), t_val, device=dev)
                eps = torch.randn(x.shape, generator=g).to(dev)
                gen_losses.append(model.gen_loss(x, ids, am, t=t, eps=eps).item())
            if per_t:
                eps = torch.randn(x.shape, generator=g_t).to(dev)  # same noise at every t
                for t_val in T_GRID:
                    t = torch.full((x.size(0),), t_val, device=dev)
                    per_t_losses[t_val].append(model.gen_loss(x, ids, am, t=t, eps=eps).item())
    model.train()
    out = {"und_nll": nll_sum / n_tok, "gen_v_mse": float(np.mean(gen_losses))}
    if per_t:
        out["gen_v_mse_t"] = {str(t_val): float(np.mean(v)) for t_val, v in per_t_losses.items()}
    return out


def route_name(args):
    name = f"ng_{args.route_side}_{args.t_star}" if args.route == "ng" else args.route
    if args.route == "band":
        name = f"band_{args.band[0]}_{args.band[1]}"
    if args.route != "none" and args.route_parts != "ffn":
        name += f"_{args.route_parts}"
    return name


def is_shallow(name, n_layers):
    """The patch embedding and the lower half of the backbone's layers."""
    m = re.match(r"lm\.model\.layers\.(\d+)\.", name)
    return name.startswith("patch_in") or (m is not None and int(m.group(1)) < n_layers // 2)


def grad_norm(grads):
    return torch.norm(torch.stack([g.norm() for g in grads if g is not None])).item()


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    if not args.no_save:
        json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)

    tok = AutoTokenizer.from_pretrained(args.lm)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_imgs = np.load(os.path.join(args.data, "train.npy"), mmap_mode="r")
    val_imgs = np.load(os.path.join(args.data, "val.npy"))[: args.n_val]
    train_caps = json.load(open(os.path.join(args.data, "train_captions.json")))
    val_caps = json.load(open(os.path.join(args.data, "val_captions.json")))[: args.n_val]
    # train_captions.json holds one caption per image, or a list of captions per image (one is sampled per step)
    multi_cap = isinstance(train_caps[0], list)
    if multi_cap:
        cap_counts = np.array([len(cs) for cs in train_caps])
        cap_offsets = np.concatenate([[0], np.cumsum(cap_counts)[:-1]])
        train_caps = [c for cs in train_caps for c in cs]
    tr_ids, tr_am = encode(tok, train_caps, args.max_txt)
    va_ids, va_am = encode(tok, val_caps, args.max_txt)
    va_x = to_pixels(val_imgs)

    model = NativeUnified(args.lm, route=args.route, t_star=args.t_star, route_side=args.route_side,
                          route_parts=args.route_parts, pred=args.pred, pos2d=args.pos2d, img_io=args.img_io,
                          route_init=args.route_init, sep_patch=args.sep_patch, band=tuple(args.band)).to(dev)
    if args.grad_ckpt:
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    ema = {k: v.clone() for k, v in model.state_dict().items()} if args.ema else None
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    n_layers = len(model.lm.model.layers)
    shallow = [is_shallow(n, n_layers) for n, _ in named]
    und_scale = [args.und_weight_shallow if args.und_weight_shallow is not None and s else args.und_weight
                 for s in shallow]
    tasks = {"und": ["und"], "gen": ["gen"], "joint": ["und", "gen"]}[args.arm]
    if args.gen_lr_shallow != 1.0 and not (args.split_adam and args.arm == "joint"):
        raise SystemExit("--gen_lr_shallow needs --split_adam and --arm joint")
    if args.clip_mode == "depth_ratio" and (args.split_adam or args.arm != "joint"):
        raise SystemExit("--clip_mode depth_ratio needs --arm joint and one shared AdamW")
    warm = min(200, args.steps // 10)
    lr_at = lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + np.cos(np.pi * min(s, args.steps) / args.steps))
    # with split_adam each loss has its own optimizer over the same parameters, and their steps add up
    opts = make_task_opts(named, shallow, tasks, args.split_adam, args.lr, (0.9, 0.95), args.gen_lr_shallow)
    opt = next(iter(opts.values()))
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_at) for o in opts.values()]
    probe = UpdateProbe(named, n_layers, opts, tasks, (0.9, 0.95)) if args.adam_probe and args.arm != "und" else None
    log = open(os.path.join(args.out, "metrics.jsonl"), "a")
    t0 = time.time()
    gnorm_sums = {k: 0.0 for k in tasks}
    gnorm_n = 0
    for step in range(1, args.steps + 1):
        idx = np.sort(np.random.choice(len(train_imgs), args.bs, replace=False))
        x = to_pixels(train_imgs[idx]).to(dev, non_blocking=True)
        cap = idx
        if multi_cap:
            cap = cap_offsets[idx] + (np.random.random(len(idx)) * cap_counts[idx]).astype(int)
        ids = tr_ids[cap].to(dev)
        am = tr_am[cap].to(dev)
        logs = {}
        task_grads = {}
        # one backward per loss so each loss's gradient norm can be measured; the summed
        # gradient is identical to backpropagating und_weight * und + gen together
        for task in tasks:
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if task == "und":
                    s, n = model.und_loss(x, ids, am)
                    loss = s / n
                else:
                    # with the default range this is exactly U[0,1], same RNG draws as before
                    u = shift_t(sample_u(x.size(0), args, dev), args.t_shift)
                    t = args.t_min + (args.t_max - args.t_min) * u
                    am_g = am
                    if args.cap_drop:  # a caption with no valid tokens is the unconditional input
                        am_g = am.clone()
                        am_g[torch.rand(x.size(0), device=dev) < args.cap_drop] = 0
                    loss = model.gen_loss(x, ids, am_g, t=t)
            logs[f"{task}_loss"] = loss.item()
            loss.backward()
            task_grads[task] = [p.grad for p in params]
            logs[f"{task}_gnorm"] = grad_norm(task_grads[task])
            gnorm_sums[task] += logs[f"{task}_gnorm"]
        gnorm_n += 1
        if probe is not None:
            probe.first_order({t: task_grads[t] for t in tasks})  # fresh gradients against the last probe's parts
        if args.clip_mode == "depth_ratio":
            lam, logs["lam_shallow"], logs["lam_deep"] = depth_ratio_scales(
                task_grads["und"], task_grads["gen"], shallow, args.rho_shallow, args.rho_deep)
            for k in ("lam_shallow", "lam_deep"):
                gnorm_sums[k] = gnorm_sums.get(k, 0.0) + logs[k]

        def scaled(task, i):
            g = task_grads[task][i]
            if g is None:
                return None
            if args.clip_mode == "per_loss" or args.split_adam:
                g = g * min(1.0, 1.0 / (logs[f"{task}_gnorm"] + 1e-6))
            elif args.clip_mode == "normalize":
                g = g / (logs[f"{task}_gnorm"] + 1e-6)
            elif args.clip_mode == "depth_ratio" and task == "und":
                g = g * lam[i]
            return und_scale[i] * g if task == "und" else g

        probe_now = probe is not None and step % args.adam_probe == 0
        if args.split_adam:
            for task in tasks:
                for i, p in enumerate(params):
                    p.grad = scaled(task, i)
                opts[task].step()
        elif probe is not None:
            by_task = {t: [scaled(t, i) for i in range(len(params))] for t in tasks}
            for i, p in enumerate(params):
                parts = [by_task[t][i] for t in tasks if by_task[t][i] is not None]
                p.grad = sum(parts) if parts else None
            clip = 1.0
            if args.clip_mode in ("global", "normalize", "depth_ratio"):
                logs["total_gnorm"] = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
                clip = min(1.0, 1.0 / (logs["total_gnorm"] + 1e-6))  # the factor clip_grad_norm_ applied
            probe.track(by_task, clip)
            del by_task
            opt.step()
        else:
            for i, p in enumerate(params):
                parts = [g for g in (scaled(task, i) for task in tasks) if g is not None]
                p.grad = sum(parts) if parts else None
            if args.clip_mode in ("global", "normalize", "depth_ratio"):
                logs["total_gnorm"] = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
        if probe_now:
            probe.record({t: task_grads[t] for t in tasks})
        for sch in scheds:
            sch.step()
        if ema:
            ema_update(ema, model, args.ema)
        if step % 20 == 0:
            print(json.dumps({"step": step, **logs, "sec": round(time.time() - t0, 1)}), flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, va_x, va_ids, va_am, dev, per_t=args.arm != "und", bs=args.eval_bs)
            rec = {"step": step, "arm": args.arm, "clip_mode": args.clip_mode, "seed": args.seed,
                   "t_range": [args.t_min, args.t_max], "t_shift": args.t_shift, "route": route_name(args), **ev,
                   **{(f"{k}_mean" if k.startswith("lam_") else f"{k}_gnorm_mean"): v / gnorm_n
                      for k, v in gnorm_sums.items()},
                   **({"adam": probe.summary()} if probe is not None else {})}
            gnorm_sums = {k: 0.0 for k in tasks}
            gnorm_n = 0
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            torch.save(model.state_dict(), os.path.join(args.out, f"step_{step}.pt"))
    if not args.no_save:
        torch.save({k: v for k, v in model.state_dict().items()}, os.path.join(args.out, "final.pt"))
        if ema:
            torch.save(ema, os.path.join(args.out, "ema.pt"))


if __name__ == "__main__":
    main()
