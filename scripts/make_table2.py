#!/usr/bin/env python3
"""Stage the runs of Table 2 under the artifact's names, run stepshare/report.py on them and write results/table2.json.

The paper's runs were trained on two clusters with their own directory names. ARMS maps each arm and seed to its
run directory (relative to --mirror, which has the layout of the cluster's $RUNS: <experiment>/<run>/ plus sample/
and probe/ JSON files). The mapping is written to results/table2_runs.json so that every row can be traced.

    python scripts/make_table2.py --mirror /path/to/runs --out results
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "..", "stepshare", "report.py")
S6 = (3, 4)  # seeds 3 and 4 of the key arms come from the second batch of runs


def pick(early, late):
    return lambda s: late(s) if s in S6 else early(s)


ARMS = {  # arm -> seed -> run directory (experiment/run)
    "gen": pick(lambda s: f"s3/gen_s{s}", lambda s: f"s6/gen_s{s}"),
    "und": pick(lambda s: f"tbase/und_s{s}", lambda s: f"s6/und_s{s}"),
    "joint": pick(lambda s: f"s3/joint_s{s}", lambda s: f"s6/joint_s{s}"),
    "joint_w01": lambda s: f"s3/joint_w01_s{s}",
    "joint_w003": pick(lambda s: f"s3/joint_w003_s{s}", lambda s: f"s6/joint_w003_s{s}"),
    "joint_w001": lambda s: f"s4/joint_w001_s{s}",
    "task": pick(lambda s: f"s4/joint_task_s{s}", lambda s: f"s6/joint_task_s{s}"),
    "task_w01": lambda s: f"s4/joint_task_w01_s{s}",
    "task_w003": pick(lambda s: f"s4/joint_task_w003_s{s}", lambda s: f"s6/joint_task_w003_s{s}"),
    "per_loss": lambda s: f"s3/joint_pl_s{s}",
    "per_task_norm": lambda s: f"s6/joint_norm_s{s}",
    "per_task_adam": lambda s: f"s6/joint_split_s{s}",
    "modal": lambda s: f"s3/joint_modal_s{s}",
    "depth_1_003": lambda s: f"s5/sh1_de003_s{s}",
    "depth_03_003": lambda s: f"s5/sh03_de003_s{s}",
    "depth_003_1": lambda s: f"s5/sh003_de1_s{s}",
    "ssadam": lambda s: f"s10/m1_b03_s{s}",
}
FIVE = ("gen", "und", "joint", "joint_w003", "task", "task_w003", "ssadam")


def seeds_of(arm):
    return [0, 1, 2, 3, 4] if arm in FIVE else [0, 1, 2]


def merged(mirror, sub):
    out = {}
    for f in sorted(glob.glob(os.path.join(mirror, sub, "*.json"))):
        with open(f) as fh:
            out.update(json.load(fh))
    return out


def stage(mirror, root):
    fid, probe = merged(mirror, "sample"), merged(mirror, "probe")
    samp, prob, mapping = {}, {}, {}
    os.makedirs(os.path.join(root, "main"), exist_ok=True)
    for arm, fn in ARMS.items():
        for s in seeds_of(arm):
            run = fn(s)
            name = f"main/{arm}_s{s}"
            src = os.path.join(mirror, run)
            if not os.path.exists(os.path.join(src, "args.json")):
                sys.exit(f"missing run directory: {src}")
            os.symlink(src, os.path.join(root, name))
            mapping.setdefault(arm, {})[str(s)] = run
            for k in (run, run + "@cfg4"):
                if k in fid:
                    samp[name + ("@cfg4" if k.endswith("@cfg4") else "")] = fid[k]
            if run in probe:
                prob[name] = probe[run]
    sample_path, probe_path = os.path.join(root, "sample_main.json"), os.path.join(root, "probe_main.json")
    json.dump(samp, open(sample_path, "w"))
    json.dump(prob, open(probe_path, "w"))
    return sample_path, probe_path, mapping


def report_args(root, sample, probe):
    args = [sys.executable, REPORT, "--runs_root", root, "--sample", sample, "--probe", probe,
            "--seeds", "0", "1", "2", "3", "4", "--gen", "main/gen_s{s}", "--dense", "main/joint_s{s}",
            "--und", "main/und_s{s}"]
    for arm in ARMS:
        if arm not in ("gen", "und", "joint"):
            args += ["--arm", f"{arm}=main/{arm}_s{{s}}"]
    return args


def parse(text):
    rows = []
    for line in text.splitlines():
        if len(line) < 30 or line.startswith(("arm", "-")):
            continue
        name, rest = line[:28].strip(), line[28:].split()
        if len(rest) != 9:
            continue
        n, r1, r4, dnll, l28, worst, inw, share, rho = rest
        num = lambda x: None if x == "--" else float(x.split("+-")[0].replace("+", ""))
        ci = lambda x: None if x == "--" else float(x.split("+-")[1]) if "+-" in x else None
        sh = None if share == "--" else [float(v) for v in share.split("/")]
        rows.append({"name": name, "n": int(n), "recovery_scale1": num(r1), "recovery_scale1_ci95": ci(r1),
                     "recovery_scale4": num(r4), "recovery_scale4_ci95": ci(r4), "dNLL": num(dnll),
                     "L28": num(l28), "worst_coco": num(worst), "worst_in100": num(inw),
                     "gen_share_pct_all_shallow_deep": sh, "rho": num(rho)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", required=True, help="runs directory with the cluster layout")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as root:
        sample, probe, mapping = stage(a.mirror, root)
        text = subprocess.run(report_args(root, sample, probe), check=True, capture_output=True, text=True).stdout
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "table2_runs.json"), "w") as f:
        json.dump(mapping, f, indent=1, sort_keys=True)
    with open(os.path.join(a.out, "table2.json"), "w") as f:
        json.dump({"columns": "recovery in percent (scale 1 and 4) with 95% t intervals over seeds; dNLL; "
                              "COCO probe difference at layer 28 and worst layer 2-28; ImageNet-100 worst layer; "
                              "generation share of the AdamW step (all, shallow, deep) in percent; gradient ratio rho",
                   "rows": parse(text)}, f, indent=1, ensure_ascii=False)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
