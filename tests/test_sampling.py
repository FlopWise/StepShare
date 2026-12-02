"""CPU check of the t shift, the gen_v refactor, the Euler sampler and the FID formula, using a tiny random Qwen3.

Run: python tests/test_sampling.py   (from the repo root)
"""
import sys

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, "stepshare")
from eval_t import T_GRID  # noqa: E402
from model import NativeUnified, gen_mask, sinusoidal  # noqa: E402
from sample import euler, fid  # noqa: E402
from train import shift_t  # noqa: E402

torch.manual_seed(0)

# 1) t shift: s = 1 is exact, s > 1 favours high noise, s and 1/s mirror each other, endpoints stay put
u = torch.rand(10000)
assert torch.equal(shift_t(u, 1.0), u), "s = 1 changed the draws"
assert shift_t(u, 3.0).mean() > 0.65 and shift_t(u, 1 / 3).mean() < 0.35
assert torch.allclose(shift_t(u, 3.0), 1 - shift_t(1 - u, 1 / 3), atol=1e-5), "s and 1/s are not mirrored"
assert shift_t(torch.tensor(0.0), 3.0) == 0 and shift_t(torch.tensor(1.0), 3.0) == 1
print("t shift ok")

# 2) the dense grid is uniform and avoids the switch at t* = 0.5
assert abs(np.mean(T_GRID) - 0.5) < 1e-9 and 0.5 not in T_GRID and min(T_GRID) > 0 and max(T_GRID) < 1
print("dense t grid ok")

# 3) gen_loss through gen_v matches the same computation written out, routed tokens included
cfg = Qwen3Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16)
nu = NativeUnified.__new__(NativeUnified)
torch.nn.Module.__init__(nu)
nu.lm = Qwen3ForCausalLM(cfg)
nu.route, nu.t_star, nu.route_side, nu.routed = "none", 0.5, "low", []
nu.p, nu.img, nu.N = 16, 32, 4
nu.pred, nu.pos2d, nu.img_io = "v", False, "linear"
nu.patch_in = torch.nn.Linear(768, 64)
nu.patch_gen = None  # no separate generation patch embedding
nu.t_mlp = torch.nn.Sequential(torch.nn.Linear(256, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64))
nu.gen_out = torch.nn.Linear(64, 768)
nu.eval()
B, T = 2, 3
x = torch.randn(B, 3, 32, 32)
eps = torch.randn(B, 3, 32, 32)
ids = torch.randint(0, 100, (B, T))
am = torch.ones(B, T, dtype=torch.long)
t = torch.tensor([0.2, 0.7])
with torch.no_grad():
    tt = t.view(B, 1, 1, 1)
    xt = tt * eps + (1 - tt) * x
    img_tok = nu.patch_in(nu.patchify(xt)) + nu.t_mlp(sinusoidal(t))[:, None]
    inp = torch.cat([nu.embed_txt(ids), img_tok], dim=1)
    mask = gen_mask(B, nu.N, T, am.bool(), x.device, inp.dtype)
    h = nu.lm.model(inputs_embeds=inp, attention_mask=mask).last_hidden_state[:, T:]
    want = ((nu.gen_out(h) - nu.patchify(eps - x)) ** 2).mean()
    assert torch.allclose(nu.gen_loss(x, ids, am, t=t, eps=eps), want, atol=1e-6), "gen_loss changed"
    assert torch.allclose(nu.unpatchify(nu.patchify(x)), x), "unpatchify is not the inverse of patchify"
print("gen_v ok")


# 4) Euler: the true velocity of a straight path reaches the clean image; t_switch picks the model
class Exact:
    """Knows x_0 and eps, so it returns the exact velocity. Counts its calls."""

    def __init__(self, x0, noise):
        self.x0, self.noise, self.calls = x0, noise, []

    def gen_v(self, xt, t, ids, am):
        self.calls.append(float(t[0]))
        return nu.patchify(self.noise - self.x0)

    def unpatchify(self, v):
        return nu.unpatchify(v)


a, b = Exact(x, eps), Exact(x, eps)
out = euler(a, b, eps.clone(), ids, am, t_switch=0.5, nfe=50)
assert torch.allclose(out, x, atol=1e-4), "Euler did not reach x_0"
assert len(a.calls) == 26 and len(b.calls) == 24, (len(a.calls), len(b.calls))
assert min(a.calls) >= 0.5 and max(b.calls) < 0.5 and a.calls[0] == 1.0
print("Euler + model switch ok")

# 5) FID: zero for identical sets, and the closed form for independent Gaussians
r = np.random.default_rng(0)
f = r.normal(size=(20000, 3))
assert abs(fid(f, f)) < 1e-6
g = r.normal(size=(20000, 3)) * 2 + 1
assert abs(fid(f, g) - (3 * 1 + 3 * (2 - 1) ** 2)) < 0.15, fid(f, g)
print("FID ok")
