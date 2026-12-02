"""CPU checks of stepshare/balance.py (StepShare-Adam and the ratio-target variant) and of the update probe under StepShare-Adam.

Run: python tests/test_balance.py   (from the repo root)
"""
import sys

import torch

sys.path.insert(0, "stepshare")
from adam_probe import UpdateProbe  # noqa: E402
from balance import depth_ratio_scales, make_task_opts  # noqa: E402

torch.manual_seed(0)
betas = (0.9, 0.95)


def toy():
    ps = [torch.nn.Parameter(torch.randn(5, 3)), torch.nn.Parameter(torch.randn(4)),
          torch.nn.Parameter(torch.randn(7)), torch.nn.Parameter(torch.randn(2, 2))]
    names = ["patch_in.w", "lm.model.layers.1.mlp.w", "lm.model.layers.3.mlp.w", "gen_out.w"]
    shallow = [True, True, False, False]
    return list(zip(names, ps)), shallow


def check_m2():
    named, shallow = toy()
    gu = [torch.randn_like(p) * 30 for _, p in named]
    gg = [torch.randn_like(p) * 0.2 for _, p in named]
    lam, ls, ld = depth_ratio_scales(gu, gg, shallow, rho_shallow=10.0, rho_deep=1.0)
    for grp, rho in ((True, 10.0), (False, 1.0)):
        nu = sum(float((lam[i] * gu[i]).pow(2).sum()) for i in range(4) if shallow[i] == grp) ** 0.5
        ng = sum(float(gg[i].pow(2).sum()) for i in range(4) if shallow[i] == grp) ** 0.5
        assert abs(nu - rho * ng) < 1e-5 * rho * ng, (grp, nu, rho * ng)
    assert lam[0] == lam[1] == ls and lam[2] == lam[3] == ld
    # a group in which generation has no gradient keeps the understanding gradient as it is
    lam, ls, ld = depth_ratio_scales(gu, [None, None, gg[2], gg[3]], shallow, 10.0, 1.0)
    assert ls == 1.0 and lam[0] == 1.0 and ld != 1.0


def step_all(opts, named, grads):
    for t, o in opts.items():
        for (_, p), g in zip(named, grads[t]):
            p.grad = g.clone()
        o.step()


def check_m1():
    """The generation step on the shallow half is beta times the plain per-task-Adam step; the probe matches."""
    named, shallow = toy()
    init = [p.detach().clone() for _, p in named]
    seq = [{"und": [torch.randn_like(p) * 30 for _, p in named], "gen": [torch.randn_like(p) * 0.3 for _, p in named]}
           for _ in range(6)]
    moves = {}
    for beta in (1.0, 0.3, 0.0):
        for (_, p), x in zip(named, init):
            p.data.copy_(x)
        opts = make_task_opts(named, shallow, ["und", "gen"], True, 1e-2, betas, gen_lr_shallow=beta)
        assert len(opts["gen"].param_groups) == (1 if beta == 1.0 else 2)
        probe = UpdateProbe(named, n_layers=4, opts=opts, tasks=["und", "gen"], betas=betas)
        gen_moves = []
        for grads in seq:
            before = [p.detach().clone() for _, p in named]
            step_all(opts, named, grads)
            got, _ = probe.parts_now()
            for i, (_, p) in enumerate(named):
                moved = p.detach() - before[i]
                assert torch.allclose(got["und"][i] + got["gen"][i], moved, atol=1e-6, rtol=1e-5), (beta, i)
            gen_moves.append([g.clone() for g in got["gen"]])
            probe.record(grads)
        moves[beta] = gen_moves
    for k in range(len(seq)):
        for i in range(4):
            want = (0.3 if shallow[i] else 1.0) * moves[1.0][k][i]
            assert torch.allclose(moves[0.3][k][i], want, atol=1e-7, rtol=1e-5), (k, i)
            if shallow[i]:
                assert float(moves[0.0][k][i].abs().max()) == 0.0


check_m2()
check_m1()
print("ok")
