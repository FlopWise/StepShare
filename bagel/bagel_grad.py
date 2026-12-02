"""Gradient ratio of BAGEL-7B-MoT's two losses at its released checkpoint.

Usage:
  python bagel_grad.py --bagel BAGEL_REPO --model BAGEL-7B-MoT --images DIR --out OUT.json [--layers 4 14 24]
DIR holds 0.jpg, 1.jpg, ... and captions.json (one list of captions per image), as written by coco_val_images.py.

Each batch mixes text-to-image samples (caption, then a VAE image with MSE loss) and captioning samples
(ViT image, prompt, caption with CE loss), packed by BAGEL's own PackedDataset.pack_sequence with its training
transforms, caption dropout and timestep sampling, so the losses are the ones BAGEL trains on, normalised as in
train/pretrain_unified_navit.py (CE summed over CE tokens, MSE averaged over MSE tokens). Each loss gets its own forward
and backward pass with the same random seed, so both see the same noise and timesteps.

For each chosen decoder layer, the understanding expert (q/k/v/o and MLP used by text and ViT tokens) and the
generation expert (the *_moe_gen copies used by VAE tokens) are kept apart. CE reaches only the understanding
expert; MSE reaches the generation expert directly and the understanding expert through attention to the
caption. As in stepshare/diag.py, each gradient is averaged over k batches twice, on independent batch sets A and
B, and <g_i^A, g_j^B> estimates <g_i, g_j> without the sampling noise; a norm of 0 means the signal is below
the noise. Mean minibatch norms are also kept, to compare with the training-time ratio of the main paper.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band_value import install_attention  # noqa: E402

PROMPT = "Describe this image."


def load(repo, model_dir, dev):
    install_attention()
    sys.path.insert(0, repo)
    from accelerate import init_empty_weights, load_checkpoint_and_dispatch
    from data.data_utils import add_special_tokens
    from modeling.autoencoder import load_ae
    from modeling.bagel import (BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig,
                                SiglipVisionModel)
    from modeling.qwen2 import Qwen2Tokenizer

    llm_config = Qwen2Config.from_json_file(os.path.join(model_dir, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_dir, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1
    vae_model, vae_config = load_ae(local_path=os.path.join(model_dir, "ae.safetensors"))
    config = BagelConfig(visual_gen=True, visual_und=True, llm_config=llm_config, vit_config=vit_config,
                         vae_config=vae_config, vit_max_num_patch_per_side=70, connector_act="gelu_pytorch_tanh",
                         latent_patch_size=2, max_latent_size=64)
    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)
    tokenizer = Qwen2Tokenizer.from_pretrained(model_dir)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
    model = load_checkpoint_and_dispatch(model, checkpoint=os.path.join(model_dir, "ema.safetensors"),
                                         device_map={"": 0}, dtype=torch.bfloat16)
    vae_model = vae_model.to(dev).eval()
    return model, vae_model, tokenizer, new_token_ids


def make_packer(repo, new_token_ids):
    from data.data_utils import get_flattened_position_ids_extrapolate
    from data.dataset_base import DataConfig, PackedDataset
    packer = PackedDataset.__new__(PackedDataset)
    packer.use_flex = False
    for k, v in new_token_ids.items():
        setattr(packer, k, v)
    # BAGEL's training defaults; max_latent_size matches the released model's latent position table
    packer.data_config = DataConfig(grouped_datasets=None, text_cond_dropout_prob=0.1, vit_cond_dropout_prob=0.4,
                                    vae_cond_dropout_prob=0.1, vae_image_downsample=16, max_latent_size=64,
                                    vit_patch_size=14, max_num_patch_per_side=70)
    packer.get_flattened_position_ids = get_flattened_position_ids_extrapolate
    return packer


def samples(images, captions, tokenizer, rng):
    """Yields (t2i, caption) sample pairs over the images in a fixed random order, with BAGEL's transforms."""
    from data.transforms import ImageTransform
    vae_t = ImageTransform(1024, 512, 16)
    vit_t = ImageTransform(980, 378, 14, max_pixels=2_007_040)
    order = rng.permutation(len(images))
    for i in order:
        img = Image.open(images[i]).convert("RGB")
        cap = captions[i][rng.integers(len(captions[i]))]
        ids = tokenizer.encode(cap)
        t2i = dict(image_tensor_list=[vae_t(img)], text_ids_list=[ids], num_tokens=0, sequence_plan=[
            {"type": "text", "enable_cfg": 1, "loss": 0, "special_token_loss": 0, "special_token_label": None},
            {"type": "vae_image", "enable_cfg": 0, "loss": 1, "special_token_loss": 0, "special_token_label": None}])
        und = dict(image_tensor_list=[vit_t(img)], text_ids_list=[tokenizer.encode(PROMPT), ids], num_tokens=0,
                   sequence_plan=[
            {"type": "vit_image", "enable_cfg": 0, "loss": 0, "special_token_loss": 0, "special_token_label": None},
            {"type": "text", "enable_cfg": 0, "loss": 0, "special_token_loss": 0, "special_token_label": None},
            {"type": "text", "enable_cfg": 0, "loss": 1, "special_token_loss": 0, "special_token_label": None}])
        yield t2i, und


def batch(packer, pairs, vae_model, dev):
    status = packer.set_sequence_status()
    for t2i, und in pairs:
        status = packer.pack_sequence(t2i, status)
        status = packer.pack_sequence(und, status)
    data = packer.to_tensor(status)
    data.pop("ce_loss_weights", None)
    out = {}
    for k, v in data.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(dev) for x in v]
        else:
            out[k] = v
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out["padded_latent"] = vae_model.encode(out.pop("padded_images"))
    return out


def groups(model, layers):
    """Parameters of the chosen layers, split into the understanding expert and the generation expert."""
    out = {}
    for L in layers:
        layer = model.language_model.model.layers[L]
        for name, p in layer.named_parameters():
            if p.dim() < 2:  # norms and biases are left out
                continue
            out.setdefault(f"L{L}/{'gen' if 'moe_gen' in name else 'und'}", []).append(p)
    return out


def main(args):
    dev = "cuda"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    model, vae_model, tokenizer, new_token_ids = load(args.bagel, args.model, dev)
    model.train()  # the packed training path; BAGEL has no dropout in the decoder
    for p in model.parameters():
        p.requires_grad_(False)
    G = groups(model, args.layers)
    for ps in G.values():
        for p in ps:
            p.requires_grad_(True)
    params = [p for ps in G.values() for p in ps]
    if args.ckpt:  # keep only each layer's input; the layer is recomputed in the backward pass
        from torch.utils.checkpoint import checkpoint
        for L, layer in enumerate(model.language_model.model.layers):
            if L >= min(args.layers):
                layer.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(layer.forward)
    sizes = {g: sum(p.numel() for p in ps) for g, ps in G.items()}
    print("loaded in", round(time.time() - t0), "s; params per group (M):", {g: round(n / 1e6) for g, n in sizes.items()}, flush=True)
    packer = make_packer(args.bagel, new_token_ids)
    names = sorted(os.listdir(args.images))
    images = [os.path.join(args.images, f) for f in names if f.endswith(".jpg")]
    images.sort(key=lambda f: int(os.path.basename(f).split(".")[0]))
    captions = json.load(open(os.path.join(args.images, "captions.json")))
    stream = samples(images, captions, tokenizer, rng)

    acc = {(s, task, g): None for s in "AB" for task in ("ce", "mse") for g in G}
    mb = {(task, g): [] for task in ("ce", "mse") for g in G}
    losses = {"ce": [], "mse": []}
    for s in "AB":
        for b in range(args.k):
            pairs = [next(stream) for _ in range(args.bs)]
            data = batch(packer, pairs, vae_model, dev)
            seed = args.seed * 100003 + len(losses["ce"])
            for task in ("ce", "mse"):
                # one forward per loss with the same seed, so both see the same noise and timesteps
                torch.manual_seed(seed)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**data)
                ce = loss["ce"].sum() / len(data["ce_loss_indexes"])
                mse = loss["mse"].mean(dim=-1).sum() / len(data["mse_loss_indexes"])
                if task == "ce":
                    losses["ce"].append(ce.item())
                    losses["mse"].append(mse.item())
                grads = list(torch.autograd.grad(ce if task == "ce" else mse, params, allow_unused=True))
                del loss, ce, mse
                i = 0
                for g, ps in G.items():
                    part = grads[i:i + len(ps)]
                    i += len(ps)
                    mb[(task, g)].append(float(torch.sqrt(sum(x.float().pow(2).sum() for x in part if x is not None)))
                                            if any(x is not None for x in part) else 0.0)
                    if task == "ce" and g.endswith("gen"):
                        continue  # CE never reaches the generation expert; its norm above is 0
                    key = (s, task, g)
                    if acc[key] is None:
                        acc[key] = torch.zeros(sizes[g], dtype=torch.float32, device=args.acc_device)
                    o = 0
                    for x, p in zip(part, G[g]):  # tensor by tensor, so no second copy of the group sits on the card
                        n = p.numel()
                        if x is not None:
                            acc[key][o:o + n].add_(x.flatten().to(args.acc_device, torch.float32))
                        o += n
                for j in range(len(grads)):
                    grads[j] = None
                del grads
            del data
            torch.cuda.empty_cache()
            print(s, b, "ce %.3f mse %.4f" % (losses["ce"][-1], losses["mse"][-1]), round(time.time() - t0), "s", flush=True)

    res = {"layers": args.layers, "k": args.k, "bs": args.bs, "n_images": len(images), "params_M": sizes,
           "loss": {t: float(np.mean(v)) for t, v in losses.items()}, "groups": {}}
    for g in G:
        A = {t: (acc[("A", t, g)] / args.k if acc[("A", t, g)] is not None else torch.zeros(sizes[g], device=args.acc_device))
             for t in ("ce", "mse")}
        B = {t: (acc[("B", t, g)] / args.k if acc[("B", t, g)] is not None else torch.zeros(sizes[g], device=args.acc_device))
             for t in ("ce", "mse")}
        ip = {f"{i}.{j}": float((A[i] @ B[j] + A[j] @ B[i]) / 2) for i in ("ce", "mse") for j in ("ce", "mse")}
        norm = {t: float(np.sqrt(max(ip[f"{t}.{t}"], 0.0))) for t in ("ce", "mse")}
        cos = ip["ce.mse"] / max(norm["ce"] * norm["mse"], 1e-30) if norm["ce"] > 0 and norm["mse"] > 0 else None
        res["groups"][g] = {"ip": ip, "norm": norm, "cos": cos,
                            "minibatch_norm": {t: float(np.mean(mb[(t, g)])) for t in ("ce", "mse")}}
    # totals over the chosen layers; per-group inner products add because the groups are disjoint
    for part in ("und", "gen"):
        tot = {k: sum(v["ip"][k] for g, v in res["groups"].items() if g.endswith(part)) for k in ("ce.ce", "mse.mse", "ce.mse")}
        mbt = {t: float(np.sqrt(sum(v["minibatch_norm"][t] ** 2 for g, v in res["groups"].items() if g.endswith(part))))
               for t in ("ce", "mse")}
        res[part] = {"norm": {t: float(np.sqrt(max(tot[f"{t}.{t}"], 0.0))) for t in ("ce", "mse")}, "ip": tot,
                     "minibatch_norm": mbt}
    u, gexp = res["und"], res["gen"]
    for w in (0.25, 1.0):
        res[f"ratio_w{w}"] = {
            "shared_noise_free": w * u["norm"]["ce"] / max(u["norm"]["mse"], 1e-30),
            "dense_equiv_noise_free": w * u["norm"]["ce"] / max(gexp["norm"]["mse"], 1e-30),
            "shared_minibatch": w * u["minibatch_norm"]["ce"] / max(u["minibatch_norm"]["mse"], 1e-30),
            "dense_equiv_minibatch": w * u["minibatch_norm"]["ce"] / max(gexp["minibatch_norm"]["mse"], 1e-30)}
    tot = u["ip"]
    res["und"]["cos"] = tot["ce.mse"] / max(u["norm"]["ce"] * u["norm"]["mse"], 1e-30) if u["norm"]["mse"] > 0 else None
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("loss", "und", "gen", "ratio_w0.25", "ratio_w1.0")}, indent=1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bagel", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[4, 14, 24])
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--bs", type=int, default=3, help="text-to-image + captioning pairs per batch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--acc_device", default="cuda", help="cpu keeps the gradient sums off a 48 GB card")
    p.add_argument("--ckpt", type=int, default=1, help="recompute decoder layers in the backward pass to save memory")
    main(p.parse_args())
