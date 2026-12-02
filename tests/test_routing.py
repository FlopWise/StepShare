"""CPU check of the FFN routing in stepshare/model.py using a tiny random Qwen3.

Run: python tests/test_routing.py   (from the repo root)
"""
import sys
import tempfile

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, "stepshare")
from model import NativeUnified, RoutedMLP  # noqa: E402

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16)
B, L = 2, 9

# 1) a single RoutedMLP: unrouted tokens use und, routed tokens use gen, gradients stay separate
mlp = RoutedMLP(Qwen3ForCausalLM(cfg).model.layers[0].mlp)
with torch.no_grad():
    mlp.gen.down_proj.weight.add_(0.1)
x = torch.randn(B, L, cfg.hidden_size)
m = torch.zeros(B, L, dtype=torch.bool)
m[0, 4:] = True
mlp.route = m
out = mlp(x)
assert torch.allclose(out[~m], mlp.und(x[~m]), atol=1e-6)
assert torch.allclose(out[m], mlp.gen(x[m]), atol=1e-6)
mlp.route = torch.zeros(B, L, dtype=torch.bool)
mlp(x).sum().backward()
assert all(p.grad is None or p.grad.abs().sum() == 0 for p in mlp.gen.parameters()), "gen got grad"
mlp.zero_grad()
mlp.route = torch.ones(B, L, dtype=torch.bool)
mlp(x).sum().backward()
assert all(p.grad is None or p.grad.abs().sum() == 0 for p in mlp.und.parameters()), "und got grad"
print("RoutedMLP ok")

# 2) whole model: with an untouched copy, routing does not change outputs; gradient
#    checkpointing recomputes with the same route and gives the same gradients
lm = Qwen3ForCausalLM(cfg)
inp = torch.randn(B, L, cfg.hidden_size)
ref = lm.model(inputs_embeds=inp).last_hidden_state.detach()
for layer in lm.model.layers:
    layer.mlp = RoutedMLP(layer.mlp)
    layer.mlp.route = m
    with torch.no_grad():
        layer.mlp.gen.up_proj.weight.mul_(1.5)
lm.train()


def grads(ckpt):
    lm.zero_grad()
    if ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        lm.gradient_checkpointing_disable()
    lm.model(inputs_embeds=inp).last_hidden_state.square().sum().backward()
    return [p.grad.clone() for p in lm.parameters() if p.grad is not None]


g0, g1 = grads(False), grads(True)
assert len(g0) == len(g1) and all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g0, g1)), "ckpt grads differ"
for layer in lm.model.layers:
    layer.mlp.route = None
assert torch.allclose(lm.model(inputs_embeds=inp).last_hidden_state, ref, atol=1e-5), "route None changed output"
print("model routing + checkpointing ok")

# 3) routing masks for the generation sequence [txt(T), img(N)]
nu = NativeUnified.__new__(NativeUnified)
nu.N, nu.t_star = 4, 0.5
t = torch.tensor([0.2, 0.7])
nu.band = (0.1, 0.5)
for route, side, want in [("task", "low", [True, True]), ("ng", "low", [True, False]), ("ng", "high", [False, True]),
                          ("modal", "low", [True, True]), ("band", "low", [True, False])]:
    nu.route, nu.route_side = route, side
    r = nu.gen_route(t, T=3)
    assert r.shape == (2, 7) and not r[:, :3].any(), (route, side)
    assert r[:, 3:].all(dim=1).tolist() == want and (r[:, 3:].any(dim=1) == r[:, 3:].all(dim=1)).all(), (route, side)
print("gen_route ok")

# 4) route_parts on the real NativeUnified: untouched copies reproduce the dense model; once
#    the copies differ only gen_loss changes; und_loss never reaches a gen copy; checkpointing
#    recomputes with the same route
with tempfile.TemporaryDirectory() as tmp:
    Qwen3ForCausalLM(cfg).save_pretrained(tmp)
    torch.manual_seed(1)
    ids = torch.randint(0, cfg.vocab_size, (B, 5))
    am = torch.ones_like(ids)
    x = torch.rand(B, 3, 32, 32) * 2 - 1
    t, eps = torch.tensor([0.2, 0.7]), torch.randn(B, 3, 32, 32)
    dense = NativeUnified(tmp, img=32)
    with torch.no_grad():
        dense.gen_out.weight.normal_(0, 0.02)
    ref_g, ref_u = dense.gen_loss(x, ids, am, t, eps).item(), dense.und_loss(x, ids, am)[0].item()
    for parts, n_routed in [("ffn", 2), ("attn", 14), ("all", 19)]:
        nu = NativeUnified(tmp, img=32, route="task", route_parts=parts)
        assert len(nu.routed) == n_routed, (parts, len(nu.routed))
        for name in ("patch_in", "t_mlp", "gen_out"):
            getattr(nu, name).load_state_dict(getattr(dense, name).state_dict())
        assert abs(nu.gen_loss(x, ids, am, t, eps).item() - ref_g) < 1e-5, parts
        with torch.no_grad():
            for mod in nu.routed:
                for p in mod.gen.parameters():
                    p.add_(0.05 * torch.randn_like(p))
        assert abs(nu.gen_loss(x, ids, am, t, eps).item() - ref_g) > 1e-4, parts
        nu.zero_grad()
        u = nu.und_loss(x, ids, am)[0]
        assert abs(u.item() - ref_u) < 1e-4, parts
        u.backward()
        assert all(p.grad is None or p.grad.abs().sum() == 0 for m in nu.routed for p in m.gen.parameters()), parts

        def gen_grads(ckpt):
            nu.zero_grad()
            if ckpt:
                nu.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                nu.lm.gradient_checkpointing_disable()
            nu.train()
            nu.gen_loss(x, ids, am, t, eps).backward()
            return {n: p.grad.clone() for n, p in nu.named_parameters() if p.grad is not None}

        g0, g1 = gen_grads(False), gen_grads(True)
        assert g0.keys() == g1.keys() and all(torch.allclose(g0[k], g1[k], atol=1e-5) for k in g0), parts
        assert all(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.gen.parameters())
                   for m in nu.routed), parts
        print(f"route_parts={parts} ok")

# 3) modal routing: image tokens of both tasks use the gen copies, text tokens the originals
with tempfile.TemporaryDirectory() as d:
    Qwen3ForCausalLM(cfg).save_pretrained(d)
    modal = NativeUnified(d, patch=16, img=32, route="modal", route_parts="all")
x = torch.randn(B, 3, 32, 32)
ids = torch.randint(0, 100, (B, 5))
am = torch.ones_like(ids)
s, n = modal.und_loss(x, ids, am)
(s / n).backward()
layer = modal.lm.model.layers[0]
assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.mlp.gen.parameters()), "und image tokens skipped the copy"
assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.mlp.und.parameters()), "und text tokens left the original"
modal.zero_grad()
assert modal.image_features(x).shape[0] == B
print("modal routing ok")

# 4) scratch copies differ from the pretrained weights; a separate patch embedding splits the two paths
with tempfile.TemporaryDirectory() as d:
    base = Qwen3ForCausalLM(cfg)
    base.save_pretrained(d)
    scratch = NativeUnified(d, patch=16, img=32, route="modal", route_parts="all", route_init="scratch")
    sep = NativeUnified(d, patch=16, img=32, sep_patch=True)
layer = scratch.lm.model.layers[0].mlp
assert not torch.allclose(layer.gen.up_proj.weight, layer.und.up_proj.weight), "scratch kept the pretrained weights"
s, n = sep.und_loss(x, ids, am)
(s / n).backward()
assert sep.patch_gen.weight.grad is None and sep.patch_in.weight.grad is not None, "understanding reached patch_gen"
sep.zero_grad(set_to_none=True)
sep.gen_loss(x, ids, am, t=torch.full((B,), 0.5)).backward()
assert sep.patch_in.weight.grad is None and sep.patch_gen.weight.grad is not None, "generation reached patch_in"
print("scratch copies and separate patch ok")

# 5) the shallow half for layer-wise understanding weights
from train import is_shallow  # noqa: E402
assert is_shallow("patch_in.weight", 28) and is_shallow("lm.model.layers.13.mlp.up_proj.weight", 28)
assert not is_shallow("lm.model.layers.14.mlp.up_proj.weight", 28) and not is_shallow("gen_out.weight", 28)
assert not is_shallow("lm.model.embed_tokens.weight", 28) and not is_shallow("lm.model.norm.weight", 28)
print("is_shallow ok")
