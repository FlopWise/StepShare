#!/usr/bin/env python3
"""Generation share of each AdamW step (the StepShare split) for the arms shown on the project page.

Reads the runs' metrics.jsonl (written with --adam_probe) and writes results/share.json. Two run directories are
needed because the runs were trained on two clusters: --runs_a holds s7/ (w = 1, w = 0.03 and per-task Adam at
seeds 0-1) and --runs_b holds s10/ (StepShare-Adam, seeds 0-4). The share is 100 * mean|d_g|^2 / (mean|d_u|^2 +
mean|d_g|^2) over the probe steps, reported overall and for the shallow and deep halves, as in stepshare/report.py.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stepshare"))
from report import share  # noqa: E402  (same definition as the Table 2 report)

ARMS = {  # arm -> (root key, run names)
    "dense_w1": ("a", ["s7/joint_s0", "s7/joint_s1"]),
    "dense_w003": ("a", ["s7/joint_w003_s0", "s7/joint_w003_s1"]),
    "per_task_adam": ("a", ["s7/joint_split_s0", "s7/joint_split_s1"]),
    "stepshare_adam": ("b", [f"s10/m1_b03_s{s}" for s in range(5)]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_a", required=True)
    ap.add_argument("--runs_b", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    roots = {"a": a.runs_a, "b": a.runs_b}
    out = {"columns": "generation share of the AdamW step in percent: all parameters, shallow half, deep half; "
                      "mean over the listed runs of the per-run share (stepshare/report.py definition)",
           "arms": {}}
    for arm, (key, runs) in ARMS.items():
        per_run = {r: share(roots[key], r) for r in runs}
        vals = [v for v in per_run.values() if v is not None]
        if not vals:
            sys.exit(f"no adam-probe records for {arm}")
        mean = [sum(v[i] for v in vals) / len(vals) for i in range(3)]
        out["arms"][arm] = {"runs": runs, "per_run": {k: v for k, v in per_run.items() if v is not None},
                            "mean_all_shallow_deep": mean}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "share.json"), "w") as f:
        json.dump(out, f, indent=1)
    for arm, d in out["arms"].items():
        print(f"{arm:16s} all {d['mean_all_shallow_deep'][0]:6.2f}  shallow {d['mean_all_shallow_deep'][1]:6.2f}  "
              f"deep {d['mean_all_shallow_deep'][2]:6.2f}  (runs {len(d['per_run'])})")


if __name__ == "__main__":
    main()
