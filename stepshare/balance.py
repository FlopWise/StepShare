"""Depth-aware update balancing for train.py: StepShare-Adam and the ratio-target variant it was compared with.

StepShare-Adam, depth-allocated per-task Adam (--split_adam --gen_lr_shallow BETA): one AdamW per task over the same
parameters (AdaTask), with the generation optimizer's learning rate multiplied by BETA on the patch embedding and
the lower half of the layers. BETA = 1 is plain per-task Adam; BETA = 0 leaves the shallow half to understanding.

Ratio-target variant, depth-wise ratio balancing (--clip_mode depth_ratio --rho_shallow C --rho_deep R): at every step the
understanding gradient of each depth group is rescaled so that its norm is RHO times the generation gradient's norm
in that group, then the two are summed, clipped to norm 1 and passed to one shared AdamW. The groups are the ones
of the depth split, the patch embedding and layers below n_layers // 2 against all other parameters.
"""
import torch


def make_task_opts(named, shallow, tasks, split, lr, betas, gen_lr_shallow=1.0):
    """One AdamW over all parameters, or one per task; with split, the generation one gets two learning rates."""
    params = [p for _, p in named]
    if not split:
        return {"all": torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=betas)}
    opts = {}
    for t in tasks:
        if t == "gen" and gen_lr_shallow != 1.0:
            groups = [{"params": [p for (_, p), s in zip(named, shallow) if s], "lr": lr * gen_lr_shallow},
                      {"params": [p for (_, p), s in zip(named, shallow) if not s], "lr": lr}]
            opts[t] = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, weight_decay=0.0, betas=betas)
        else:
            opts[t] = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=betas)
    return opts


@torch.no_grad()
def depth_ratio_scales(und_grads, gen_grads, shallow, rho_shallow, rho_deep, eps=1e-12):
    """Per-parameter factors for the understanding gradient, and the two group factors.

    In each group the factor is rho * |g_gen| / |g_und| over that group's parameters. A group in which either task
    has no gradient keeps the understanding gradient unscaled (factor 1).
    """
    sq = {}
    for key, grads in (("und", und_grads), ("gen", gen_grads)):
        for grp in (True, False):
            vals = [g.float().pow(2).sum() for g, s in zip(grads, shallow) if g is not None and s == grp]
            sq[key, grp] = float(torch.stack(vals).sum()) if vals else 0.0
    lam = {}
    for grp, rho in ((True, rho_shallow), (False, rho_deep)):
        nu, ng = sq["und", grp] ** 0.5, sq["gen", grp] ** 0.5
        lam[grp] = rho * ng / (nu + eps) if nu > 0 and ng > 0 else 1.0
    return [lam[s] for s in shallow], lam[True], lam[False]
