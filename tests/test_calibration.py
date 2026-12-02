"""CPU check of the platform calibration options (x prediction, 2D positions, logit-normal t, caption dropout
with CFG, EMA, conv input), using a tiny random Qwen3.

Run: python tests/test_calibration.py   (from the repo root)
"""
import argparse
import json
import os
import sys
import tempfile

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, "stepshare")
from model import NativeUnified, sincos_2d  # noqa: E402
from probe import load_model  # noqa: E402
from sample import euler  # noqa: E402
from train import ema_update, sample_u  # noqa: E402

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16)
B, T = 2, 5
ids = torch.randint(0, cfg.vocab_size, (B, T))
am = torch.ones_like(ids)
x = torch.rand(B, 3, 32, 32) * 2 - 1
eps = torch.randn(B, 3, 32, 32)

# 1) logit-normal t: the papers' mu = -0.8 with t=1 clean becomes median 0.69 and 16% below 0.5 here
a = argparse.Namespace(t_dist="logit_normal", t_mu=0.8, t_sigma=0.8)
u = sample_u(200000, a, "cpu")
assert abs(u.median() - 0.69) < 0.005 and abs((u < 0.5).float().mean() - 0.159) < 0.005, (u.median(), (u < 0.5).float().mean())
assert 0 <= u.min() and u.max() <= 1
print("logit-normal t ok")

# 2) the 2D embedding gives every token its own code, and tokens in a row or column share half of it
pe = sincos_2d(4, 64)
assert pe.shape == (16, 64) and torch.cdist(pe, pe).fill_diagonal_(1).min() > 1e-3
assert torch.equal(pe[0, :32], pe[3, :32]) and torch.equal(pe[0, 32:], pe[12, 32:])
print("2D positions ok")

with tempfile.TemporaryDirectory() as tmp:
    Qwen3ForCausalLM(cfg).save_pretrained(tmp)

    # 3) defaults keep the checkpoint layout, and the new options add no saved tensors except conv I/O
    plain = NativeUnified(tmp, img=32).eval()
    assert isinstance(plain.gen_out, torch.nn.Linear) and "pos_emb" not in plain.state_dict()
    assert plain.state_dict().keys() == NativeUnified(tmp, img=32, pos2d=True, pred="x").state_dict().keys()
    print("defaults ok")

    # 4) x prediction: a head that outputs the true patches gives the true v above the clip, and the
    #    clipped v below it; Euler then reaches x_0 except for the known residual of the clip
    nu = NativeUnified(tmp, img=32, pred="x").eval()
    with torch.no_grad():
        v_zero = nu.gen_v(x, torch.tensor([0.5, 0.5]), ids, am)
        assert torch.allclose(v_zero, nu.patchify(x) / 0.5, atol=1e-5), "zero-init head should predict x = 0"
        del nu.gen_out
        nu.gen_out = lambda h: nu.patchify(x)
        t = torch.tensor([0.2, 0.7])
        tt = t.view(B, 1, 1, 1)
        v = nu.gen_v(tt * eps + (1 - tt) * x, t, ids, am)
        assert torch.allclose(v, nu.patchify(eps - x), atol=1e-4), "x prediction did not give the true v"
        t = torch.tensor([0.01, 0.01])
        tt = t.view(B, 1, 1, 1)
        v = nu.gen_v(tt * eps + (1 - tt) * x, t, ids, am)
        assert torch.allclose(v, nu.patchify(eps - x) * 0.2, atol=1e-4), "t below the clip"
        out = euler(nu, nu, eps.clone(), ids, am, t_switch=0.5, nfe=50)
        assert torch.allclose(out, x + 0.0144 * (eps - x), atol=1e-3), "Euler with x prediction"
    print("x prediction ok")

    # 5) conv input keeps the token count and the order of patchify: a change inside the top right
    #    patch moves that token alone, at both positions of the 2D embedding
    nu = NativeUnified(tmp, img=32, img_io="conv", pos2d=True).eval()
    with torch.no_grad():
        tok = nu.embed_img(x)
        y = x.clone()
        y[:, :, :16, 16:] += 0.5
        changed = (nu.embed_img(y) - tok).abs().sum(-1) > 1e-6
    assert tok.shape == (B, 4, 64) and changed[:, 1].all() and not changed[:, [0, 2, 3]].any()
    assert (nu.gen_out[-1].weight == 0).all() and nu.gen_v(x, torch.tensor([0.5, 0.5]), ids, am).abs().max() == 0
    assert isinstance(nu.und_loss(x, ids, am)[0].item(), float) and nu.image_features(x).shape == (B, 3, 64)
    print("conv input and 2D positions ok")

    # 6) a caption with no valid tokens: the output ignores the caption and stays finite
    nu = NativeUnified(tmp, img=32).eval()
    with torch.no_grad():
        nu.gen_out.weight.normal_(0, 0.02)
        t = torch.tensor([0.3, 0.6])
        v0 = nu.gen_v(x, t, ids, torch.zeros_like(am))
        v1 = nu.gen_v(x, t, torch.randint(0, cfg.vocab_size, (B, T)), torch.zeros_like(am))
        v2 = nu.gen_v(x, t, ids, am)
    assert v0.isfinite().all() and torch.allclose(v0, v1, atol=1e-5) and not torch.allclose(v0, v2, atol=1e-3)
    print("null caption ok")


    # 7) CFG: Euler moves along v_null + w * (v - v_null); w = 1 skips the second call
    class Stub:
        def __init__(self):
            self.calls = 0

        def gen_v(self, xt, t, i, mask):
            self.calls += 1
            return torch.full((B, 4, 768), 2.0 if mask.any() else 1.0)

        def unpatchify(self, v):
            return nu.unpatchify(v)


    s = Stub()
    start = torch.zeros(B, 3, 32, 32)
    assert torch.allclose(euler(s, s, start, ids, am, 0.5, 10), torch.full_like(start, -2.0)) and s.calls == 10
    s = Stub()
    assert torch.allclose(euler(s, s, start, ids, am, 0.5, 10, cfg=3.0), torch.full_like(start, -4.0)) and s.calls == 20
    print("CFG ok")

    # 8) EMA follows the weights at the given decay, and RUN@ema loads it with the options in args.json
    nu = NativeUnified(tmp, img=32, pred="x", pos2d=True, img_io="conv")
    ema = {k: v.clone() for k, v in nu.state_dict().items()}
    with torch.no_grad():
        nu.t_mlp[0].weight.add_(1.0)
    before = ema["t_mlp.0.weight"].clone()
    ema_update(ema, nu, 0.9)
    assert torch.allclose(ema["t_mlp.0.weight"], before + 0.1, atol=1e-5), "EMA update"
    run = os.path.join(tmp, "run")
    os.makedirs(run)
    json.dump({"lm": tmp, "pred": "x", "pos2d": True, "img_io": "conv"}, open(os.path.join(run, "args.json"), "w"))
    torch.save(nu.state_dict(), os.path.join(run, "final.pt"))
    torch.save(ema, os.path.join(run, "ema.pt"))
    # args.json has no img size, so load_model builds 256 px; the checkpoint layout does not depend on it
    m_final, m_ema = load_model(run, tmp, "cpu"), load_model(run + "@ema", tmp, "cpu")
    assert m_final.pred == "x" and m_final.pos2d and m_final.img_io == "conv"
    assert torch.equal(m_final.t_mlp[0].weight, nu.t_mlp[0].weight)
    assert torch.equal(m_ema.t_mlp[0].weight, ema["t_mlp.0.weight"])
    print("EMA and checkpoint tags ok")
print("all ok")
