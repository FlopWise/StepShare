"""CPU check of stepshare/adam_probe.py: the two task parts add up to the step AdamW actually takes.

Run: python tests/test_adam_probe.py   (from the repo root)
"""
import sys

import torch

sys.path.insert(0, "stepshare")
from adam_probe import UpdateProbe  # noqa: E402

torch.manual_seed(0)
betas = (0.9, 0.95)


def run(split):
    p1 = torch.nn.Parameter(torch.randn(5, 3))
    p2 = torch.nn.Parameter(torch.randn(7))
    named = [("lm.model.layers.0.mlp.w", p1), ("lm.model.layers.3.mlp.w", p2)]
    params = [p1, p2]
    tasks = ["und", "gen"]
    opts = {t: torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0, betas=betas) for t in tasks} if split else \
        {"all": torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0, betas=betas)}
    probe = UpdateProbe(named, n_layers=4, opts=opts, tasks=tasks, betas=betas)
    assert probe.groups == ["shallow", "deep"]
    for step in range(1, 8):
        parts = {"und": [torch.randn_like(p) * 30 for p in params], "gen": [torch.randn_like(p) * 0.3 for p in params]}
        before = [p.detach().clone() for p in params]
        if split:
            for t in tasks:
                for p, g in zip(params, parts[t]):
                    p.grad = g.clone()
                opts[t].step()
        else:
            for p, gu, gg in zip(params, parts["und"], parts["gen"]):
                p.grad = gu + gg
            total = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            clip = min(1.0, 1.0 / (total + 1e-6))
            probe.track(parts, clip)
            opts["all"].step()
        got, err = probe.parts_now()
        for i, p in enumerate(params):
            moved = p.detach() - before[i]
            assert torch.allclose(got["und"][i] + got["gen"][i], moved, atol=1e-6, rtol=1e-5), (split, step, i)
        assert err < 1e-5, err
        probe.record({"und": parts["und"], "gen": parts["gen"]})
        probe.first_order({"und": parts["und"], "gen": parts["gen"]})
    s = probe.summary()
    assert s["n"] == 7 and abs(s["all.uu"] - s["shallow.uu"] - s["deep.uu"]) < 1e-9
    return s


def run_gen_only():
    """Generation-only training: the probe's one part is the whole AdamW step."""
    p = torch.nn.Parameter(torch.randn(6))
    named = [("lm.model.layers.1.mlp.w", p)]
    opts = {"all": torch.optim.AdamW([p], lr=1e-2, weight_decay=0.0, betas=betas)}
    probe = UpdateProbe(named, n_layers=4, opts=opts, tasks=["gen"], betas=betas)
    sq = 0.0
    for step in range(1, 6):
        g = torch.randn_like(p) * 3
        before = p.detach().clone()
        p.grad = g.clone()
        total = torch.nn.utils.clip_grad_norm_([p], 1.0).item()
        probe.track({"gen": [g]}, min(1.0, 1.0 / (total + 1e-6)))
        opts["all"].step()
        got, err = probe.parts_now()
        assert torch.allclose(got["gen"][0], p.detach() - before, atol=1e-6, rtol=1e-5) and err < 1e-5
        sq += float((p.detach() - before).pow(2).sum())
        probe.record({"gen": [g]})
    s = probe.summary()
    assert s["all.uu"] == 0.0 and s["all.ug"] == 0.0 and abs(s["all.gg"] - sq / 5) < 1e-9, s


shared, split = run(False), run(True)
run_gen_only()
print("shared Adam: generation share of the update's squared norm", round(shared["all.gg"] / (shared["all.uu"] + shared["all.gg"]), 4))
print("per-task Adam: generation share", round(split["all.gg"] / (split["all.uu"] + split["all.gg"]), 4))
print("ok")
