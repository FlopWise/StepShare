"""Summarize runs: final-step metrics per (arm, clip_mode, t_range, route, t_shift), mean and std over seeds.

Usage: python summarize.py RUNS_DIR [BASELINE_DIR ...]
Reads <dir>/<run>/metrics.jsonl from every directory given. Transfer gains are relative changes of
each joint group against single-task baselines (negative = joint is better, since both are losses):
  dU = (und_nll(joint) - und_nll(und)) / und_nll(und)          und baseline: full-range und arm
  dG = (gen_v_mse(joint) - gen_v_mse(gen)) / gen_v_mse(gen)    gen baseline: gen arm with the same
                                                                t_range and t_shift if one exists, else unshifted full range
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

FULL = (0.0, 1.0)


def load(dirs):
    groups = defaultdict(list)
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "*", "metrics.jsonl"))):
            recs = [json.loads(line) for line in open(path)]
            if not recs:
                continue
            last = recs[-1]
            key = (last["arm"], last.get("clip_mode", "global"), tuple(last.get("t_range", FULL)),
                   last.get("route", "none"), last.get("t_shift", 1.0))
            groups[key].append(last)
    return groups


def ms(xs):
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():.4f} ± {xs.std(ddof=1) if len(xs) > 1 else 0:.4f} (n={len(xs)})"


def main():
    groups = load(sys.argv[1:])
    print("| arm | clip | t_range | route | t_shift | step | und_nll | gen_v_mse | und_gnorm | gen_gnorm |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (arm, clip, tr, route, shift), recs in sorted(groups.items()):
        row = [arm, clip, f"[{tr[0]}, {tr[1]}]", route, str(shift), str(recs[0]["step"])]
        for key in ("und_nll", "gen_v_mse", "und_gnorm_mean", "gen_gnorm_mean"):
            trained = arm == "joint" or key.startswith(arm)  # skip the objective an arm never trains
            vals = [r[key] for r in recs if key in r]
            row.append(ms(vals) if trained and vals else "—")
        print("| " + " | ".join(row) + " |")

    und = [r["und_nll"] for r in groups.get(("und", "global", FULL, "none", 1.0), [])]
    for (arm, clip, tr, route, shift), joint in sorted(groups.items()):
        if arm != "joint" or not und:
            continue
        gen_recs = groups.get(("gen", "global", tr, "none", shift)) or groups.get(("gen", "global", FULL, "none", 1.0), [])
        gen_tr = tuple(gen_recs[0].get("t_range", FULL)) if gen_recs else None
        gen_shift = gen_recs[0].get("t_shift", 1.0) if gen_recs else None
        du = [(r["und_nll"] - np.mean(und)) / np.mean(und) * 100 for r in joint]
        line = f"\njoint[{clip}, t={list(tr)}, route={route}, shift={shift}]: dU = {ms(du)} %"
        if gen_recs:
            gen = np.mean([r["gen_v_mse"] for r in gen_recs])
            line += (f"   dG = {ms([(r['gen_v_mse'] - gen) / gen * 100 for r in joint])} %"
                     f" (gen baseline t={list(gen_tr)}, shift={gen_shift})")
        print(line)
        jt = [r["gen_v_mse_t"] for r in joint if "gen_v_mse_t" in r]
        gt = [r["gen_v_mse_t"] for r in gen_recs if "gen_v_mse_t" in r]
        if jt and gt:
            print("  per-t dG %:", "  ".join(
                f"{t}: {np.mean([(d[t] - np.mean([g[t] for g in gt])) / np.mean([g[t] for g in gt]) * 100 for d in jt]):+.1f}"
                for t in jt[0]))


if __name__ == "__main__":
    main()
