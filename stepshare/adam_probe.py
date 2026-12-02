"""Splits each AdamW step into the part each task contributes, for train.py --adam_probe.

With one AdamW over the summed gradient, the first moment is linear in the gradients, so it is the sum of one
exponential average per task, m = m_und + m_gen, while the denominator sqrt(v) + eps is shared. The step
-lr / (1 - beta1^t) * m / (sqrt(v / (1 - beta2^t)) + eps) therefore splits exactly into one part per task, after
Adam's per-coordinate preconditioning and after clipping (the clip factor scales both parts). With one AdamW per
task (--split_adam), each task's part is its own optimizer's step.

Every probe step records, per parameter group, the squared norms and the inner product of the two parts. At the
same step and at the next one, the gradients of the two losses are dotted with each part. Their average
(the trapezoid rule along the step) estimates the change of each loss caused by each task's part; the gradient
before the step alone overstates the decrease, because the step was built from it, and the gradient after it
alone understates it when Adam overshoots, so both are kept.
"""
import re

import torch

GROUPS = ("shallow", "deep", "other")


def group_of(name, n_layers):
    if name.startswith("patch_in"):
        return "shallow"
    m = re.match(r"lm\.model\.layers\.(\d+)\.", name)
    if m is None:
        return "other"
    return "shallow" if int(m.group(1)) < n_layers // 2 else "deep"


def adam_part(m, v, step, lr, betas, eps):
    """The AdamW step (no weight decay) that first moment m would give under second moment v."""
    b1, b2 = betas
    denom = (v.sqrt() / (1 - b2 ** step) ** 0.5).add_(eps)
    return m / denom * (-lr / (1 - b1 ** step))


class UpdateProbe:
    def __init__(self, named, n_layers, opts, tasks, betas):
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.groups = [group_of(n, n_layers) for n in self.names]
        self.opts, self.tasks, self.betas = opts, tasks, betas
        self.shared = list(opts) == ["all"]
        # the param group holding each parameter, per optimizer: groups can differ in lr (balance.py, StepShare-Adam)
        self.group_idx = {k: {id(p): gi for gi, grp in enumerate(o.param_groups) for p in grp["params"]}
                          for k, o in opts.items()}
        # one first-moment average per task, only needed when the tasks share an optimizer
        self.m = {t: [torch.zeros_like(p, dtype=torch.float32) for p in self.params] for t in tasks} if self.shared else None
        self.pending = None
        self.reset()

    def reset(self):
        self.sums = {"n": 0, "n_fo": 0, "m_err": 0.0}
        for g in GROUPS + ("all",):
            for k in ("uu", "gg", "ug"):
                self.sums[f"{g}.{k}"] = 0.0
        for when in ("fo0", "fo1"):
            for loss in self.tasks:
                for by in self.tasks:
                    self.sums[f"{when}.{loss}_by_{by}"] = 0.0

    @torch.no_grad()
    def track(self, parts, clip):
        """parts[task][i]: the gradient task i adds to parameter i before clipping (None if none); clip: the factor."""
        if not self.shared:
            return
        b1 = self.betas[0]
        for t in self.tasks:
            for m, g in zip(self.m[t], parts[t]):
                m.mul_(b1)
                if g is not None:
                    m.add_(g.float(), alpha=(1 - b1) * clip)

    @torch.no_grad()
    def parts_now(self):
        """Each task's part of the step just taken, per parameter, plus the error of m_und + m_gen against Adam's m."""
        out = {t: [] for t in self.tasks}
        err_num = err_den = 0.0
        for i, p in enumerate(self.params):
            if self.shared:
                opt = self.opts["all"]
                st = opt.state[p]
                pg = opt.param_groups[self.group_idx["all"][id(p)]]
                lr, eps = pg["lr"], pg["eps"]
                step = float(st["step"])
                for t in self.tasks:
                    out[t].append(adam_part(self.m[t][i], st["exp_avg_sq"].float(), step, lr, self.betas, eps))
                total = sum(self.m[t][i] for t in self.tasks)
                err_num += float((total - st["exp_avg"].float()).pow(2).sum())
                err_den += float(st["exp_avg"].float().pow(2).sum())
            else:
                for t in self.tasks:
                    opt = self.opts[t]
                    st = opt.state.get(p)
                    if not st:
                        out[t].append(torch.zeros_like(p, dtype=torch.float32))
                        continue
                    pg = opt.param_groups[self.group_idx[t][id(p)]]
                    lr, eps = pg["lr"], pg["eps"]
                    out[t].append(adam_part(st["exp_avg"].float(), st["exp_avg_sq"].float(), float(st["step"]), lr,
                                            self.betas, eps))
        return out, (err_num / err_den) ** 0.5 if err_den > 0 else 0.0

    @torch.no_grad()
    def dot(self, raw, parts, key):
        for loss in self.tasks:
            for by in self.tasks:
                s = 0.0
                for gr, d in zip(raw[loss], parts[by]):
                    if gr is not None:
                        s += float((gr.float() * d).sum())
                self.sums[f"{key}.{loss}_by_{by}"] += s

    @torch.no_grad()
    def record(self, raw):
        """Call right after the optimizer step of a probe step; raw[loss] are this step's unweighted gradients."""
        parts, err = self.parts_now()
        self.dot(raw, parts, "fo0")
        # a single-task run (generation only) has one part, the whole step; the missing part counts as zero
        u, g = parts.get("und"), parts.get("gen")
        for i, grp in enumerate(self.groups):
            uu = float(u[i].pow(2).sum()) if u is not None else 0.0
            gg = float(g[i].pow(2).sum()) if g is not None else 0.0
            ug = float((u[i] * g[i]).sum()) if u is not None and g is not None else 0.0
            for key in (grp, "all"):
                self.sums[f"{key}.uu"] += uu
                self.sums[f"{key}.gg"] += gg
                self.sums[f"{key}.ug"] += ug
        self.sums["n"] += 1
        self.sums["m_err"] = max(self.sums["m_err"], err)
        self.pending = parts

    @torch.no_grad()
    def first_order(self, raw):
        """raw[loss][i]: this step's unweighted gradient of each loss, dotted with the parts stored at the last probe."""
        if self.pending is None:
            return
        self.dot(raw, self.pending, "fo1")
        self.sums["n_fo"] += 1
        self.pending = None

    def summary(self):
        n, nf = max(self.sums["n"], 1), max(self.sums["n_fo"], 1)
        out = {"n": self.sums["n"], "m_err": self.sums["m_err"]}
        for k, v in self.sums.items():
            if "." in k:
                out[k] = v / (nf if k.startswith("fo1.") else n)
        self.reset()
        return out
