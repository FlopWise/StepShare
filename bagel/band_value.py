"""What does an error in one noise band cost the final sample, on a public unified model? Inference only.

Usage (in the BAGEL environment):
  python band_value.py --bagel BAGEL_REPO --model MODEL_DIR --captions CAPS.json --ref REF.npy [REF.npy ...] --out OUT.json
    --band -1 | K [--sigma S] [--start I --n N]
The sampler's steps are split into --n_bands groups of equal size, high noise first. In group K each predicted velocity
gets isotropic noise of standard deviation S times the prediction's own RMS. Band -1 is the clean baseline. Every band
sees the same captions and starting noise, and equal step counts, so bands differ only in where the error lands.
Results are written when the band finishes. Features and 256-pixel images are kept, so FID can be recomputed against any
reference and other metrics can be added without sampling again.
BAGEL imports flash_attn, which has no prebuilt wheels; install_attention gives it the same exact attention from PyTorch.
"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stepshare"))


def install_attention():
    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, causal=False):
        """q, k, v are (total length, heads, head dim), packed by the cumulative lengths. With a shorter query
        and causal, the last query lines up with the last key, as in flash_attn."""
        out = []
        for i in range(len(cu_seqlens_q) - 1):
            qi = q[cu_seqlens_q[i]:cu_seqlens_q[i + 1]].transpose(0, 1)[None]
            ki = k[cu_seqlens_k[i]:cu_seqlens_k[i + 1]].transpose(0, 1)[None]
            vi = v[cu_seqlens_k[i]:cu_seqlens_k[i + 1]].transpose(0, 1)[None]
            # Qwen2 shares each key and value head among several query heads
            ki = ki.repeat_interleave(qi.shape[1] // ki.shape[1], dim=1)
            vi = vi.repeat_interleave(qi.shape[1] // vi.shape[1], dim=1)
            mask = None
            if causal:
                lq, lk = qi.shape[2], ki.shape[2]
                mask = torch.ones(lq, lk, dtype=torch.bool, device=q.device).tril(lk - lq)
            out.append(F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask)[0].transpose(0, 1))
        return torch.cat(out)

    # transformers must keep treating flash_attn as absent; only BAGEL's own import should see this stand-in
    import transformers.utils.import_utils as iu
    available = iu._is_package_available
    iu._is_package_available = lambda name: False if name == "flash_attn" else available(name)
    mod = types.ModuleType("flash_attn")
    mod.flash_attn_varlen_func = flash_attn_varlen_func
    sys.modules.setdefault("flash_attn", mod)


def load_bagel(repo, model_dir, dev):
    install_attention()
    sys.path.insert(0, repo)
    from accelerate import infer_auto_device_map, init_empty_weights, load_checkpoint_and_dispatch
    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from inferencer import InterleaveInferencer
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
    # as in BAGEL's notebook: the hooks are what move prompt tensors onto the card
    device_map = infer_auto_device_map(model, max_memory={0: "80GiB"}, no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"])
    for k in ("language_model.model.embed_tokens", "time_embedder", "latent_pos_embed", "vae2llm", "llm2vae", "connector",
              "vit_pos_embed"):
        device_map[k] = 0
    model = load_checkpoint_and_dispatch(model, checkpoint=os.path.join(model_dir, "ema.safetensors"), device_map=device_map,
                                         offload_buffers=True, dtype=torch.bfloat16, force_hooks=True,
                                         offload_folder=os.path.join(model_dir, ".offload"))
    model.eval()
    vae_model = vae_model.to(dev, dtype=torch.float32).eval()
    decode = vae_model.decode

    def decode_float(z):  # the decoder stays in float32, out of the sampler's mixed precision
        with torch.autocast("cuda", enabled=False):
            return decode(z.to(dev).float())

    vae_model.decode = decode_float
    inferencer = InterleaveInferencer(model=model, vae_model=vae_model, tokenizer=tokenizer,
                                      vae_transform=ImageTransform(1024, 512, 16),
                                      vit_transform=ImageTransform(980, 224, 14), new_token_ids=new_token_ids)
    return model, inferencer


class Injector:
    """Wraps the model's flow step: step i of the sampler gets noise if it falls in the chosen group."""

    def __init__(self, model, steps, n_bands, band, sigma):
        self.model, self.orig = model, model._forward_flow
        self.groups = np.array_split(np.arange(steps), n_bands)
        self.hit = set(self.groups[band].tolist()) if band >= 0 else set()
        self.sigma, self.i, self.gen = sigma, 0, None
        model._forward_flow = self

    def reset(self, seed, device):
        self.i = 0
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def __call__(self, *a, **k):
        v = self.orig(*a, **k)
        if self.i in self.hit:
            rms = v.float().pow(2).mean().sqrt()
            eps = torch.randn(v.shape, generator=self.gen, device=self.gen.device)
            v = v + (self.sigma * rms.to(eps.device) * eps).to(v.device, dtype=v.dtype)
        self.i += 1
        return v


def main(args):
    from sample import Inception, fid
    from train import to_pixels

    dev = "cuda"
    model, inferencer = load_bagel(args.bagel, args.model, dev)
    net = Inception(torch.device(dev))
    real = []
    for path in args.ref:
        arr = np.load(path, mmap_mode="r")
        real += [net(to_pixels(arr[i:i + 64]).to(dev)) for i in range(0, len(arr), 64)]
    real = np.concatenate(real)
    caps = json.load(open(args.captions))
    inj = Injector(model, args.steps - 1, args.n_bands, args.band, args.sigma)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    name = "clean" if args.band < 0 else f"band{args.band}_sigma{args.sigma:g}"
    feats_path = f"{os.path.splitext(args.out)[0]}_{name}_{args.start}.npy"
    imgs_path = f"{os.path.splitext(args.out)[0]}_{name}_{args.start}_x.npy"
    feats, xs, t0 = [], [], time.time()
    for i in range(args.start, args.start + args.n):
        torch.manual_seed(i)
        inj.reset(i, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = inferencer(text=caps[i % len(caps)], image_shapes=(args.res, args.res), num_timesteps=args.steps,
                             cfg_text_scale=args.cfg, cfg_img_scale=1.0, cfg_interval=[0.4, 1.0], timestep_shift=3.0,
                             cfg_renorm_min=0.0, cfg_renorm_type="global")["image"]
        x = np.asarray(img.convert("RGB").resize((256, 256)), dtype=np.uint8)[None]
        xs.append(x)
        feats.append(net(to_pixels(x).to(dev)))
        if (i - args.start) % 50 == 0:
            print(name, i, round(time.time() - t0), "s", flush=True)
            np.save(feats_path, np.concatenate(feats))
        if i == args.start:
            img.save(f"{os.path.splitext(args.out)[0]}_{name}.png")
    feats = np.concatenate(feats)
    np.save(feats_path, feats)
    np.save(imgs_path, np.concatenate(xs))
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    results[f"{name}_{args.start}"] = {"fid": fid(feats, real), "n": len(feats), "steps": args.steps, "res": args.res,
                                       "cfg": args.cfg, "sigma": args.sigma, "sec": time.time() - t0,
                                       "groups": [g.tolist() for g in inj.groups]}
    print(name, results[f"{name}_{args.start}"]["fid"], flush=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bagel", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--ref", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--band", type=int, default=-1)
    p.add_argument("--n_bands", type=int, default=5)
    p.add_argument("--sigma", type=float, default=0.2)
    p.add_argument("--steps", type=int, default=31, help="BAGEL counts endpoints, so this gives 30 model steps")
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=3000)
    main(p.parse_args())
