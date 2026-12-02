"""Table-2-style summary of a set of arms: FID recovery, caption NLL, probe differences and StepShare's split.

Usage:
  python report.py --runs_root RUNS --sample RUNS/sample/*.json --probe RUNS/probe/*.json --seeds 0 1 2 3 4 \
      --gen main/gen_s{s} --dense main/joint_s{s} --und main/und_s{s} \
      --arm "Dense, 0.03=main/joint_w003_s{s}" --arm "StepShare-Adam=main/ssadam_s{s}" [...]

Run names are the last two path components of each run directory, as sample.py and probe.py write them, and {s} is
replaced by the seed; RUNS/<name>/ holds a run's args.json and metrics.jsonl. For each arm, over the seeds that have
an FID entry:
  recovery   100 (FID_dense - FID_arm) / (FID_dense - FID_gen), paired by seed, at guidance scales 1 and 4;
  dNLL       final caption NLL minus that of understanding-only of the same seed;
  L28, worst COCO probe points over understanding-only of the same seed at layer 28, and the lowest of layers 2..28
             of the seed-averaged difference profile; IN-100 worst likewise;
  gen share  StepShare's generation share of the AdamW step, mean |d_g|^2 / (mean |d_u|^2 + mean |d_g|^2) over the
             probe steps (train.py --adam_probe), overall and in the shallow (patch embedding, layers < n/2) and deep
             halves, mean over seeds;
  rho        w times the geometric mean over logging intervals of |g_und| / |g_gen| (minibatch norms).
Intervals are 95% t intervals over seeds.
"""
import argparse
import json
import math
import os

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def load(paths):
    out = {}
    for p in paths:
        with open(p) as f:
            out.update(json.load(f))
    return out


def ci(v, digits=1):
    v = [x for x in v if x is not None]
    if not v:
        return "--"
    m = sum(v) / len(v)
    if len(v) < 2:
        return f"{m:.{digits}f}"
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
    half = T95.get(len(v), 1.96) * sd / len(v) ** 0.5
    return f"{m:.{digits}f}+-{half:.{digits}f}"


def records(root, run):
    p = os.path.join(root, run, "metrics.jsonl")
    if not root or not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def weight(root, run):
    p = os.path.join(root, run, "args.json")
    if not root or not os.path.exists(p):
        return 1.0
    with open(p) as f:
        return json.load(f).get("und_weight", 1.0)


def final_nll(root, run):
    nll = [r["und_nll"] for r in records(root, run) if r.get("und_nll") is not None]
    return nll[-1] if nll else None


def share(root, run):
    """Generation share of the AdamW step (all, shallow, deep), in percent."""
    a = [r["adam"] for r in records(root, run) if r.get("adam", {}).get("n", 0) > 0]
    if not a:
        return None
    out = []
    for g in ("all", "shallow", "deep"):
        uu, gg = sum(x[f"{g}.uu"] for x in a), sum(x[f"{g}.gg"] for x in a)
        out.append(100 * gg / (uu + gg) if uu + gg > 0 else None)
    return out


def rho(root, run):
    r = [x for x in records(root, run) if x.get("und_gnorm_mean") and x.get("gen_gnorm_mean")]
    if not r:
        return None
    logs = [math.log(x["und_gnorm_mean"] / x["gen_gnorm_mean"]) for x in r]
    return weight(root, run) * math.exp(sum(logs) / len(logs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", nargs="+", required=True, help="sample.py output files")
    p.add_argument("--probe", nargs="*", default=[], help="probe.py output files")
    p.add_argument("--runs_root", default="", help="directory holding the run directories (for NLL, share and rho)")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--gen", required=True, help="generation-only control, e.g. main/gen_s{s}")
    p.add_argument("--dense", required=True, help="dense 1:1 control, e.g. main/joint_s{s}")
    p.add_argument("--und", required=True, help="understanding-only control, e.g. main/und_s{s}")
    p.add_argument("--arm", action="append", default=[], help="NAME=PATTERN, repeatable")
    a = p.parse_args()
    fid_all, probe_all = load(a.sample), load(a.probe)

    def fid(run, cfg):
        return fid_all.get(run + ("@cfg4" if cfg == 4 else ""), {}).get("fid")

    def rec(pat, s, cfg):
        x, g, d = fid(pat.format(s=s), cfg), fid(a.gen.format(s=s), cfg), fid(a.dense.format(s=s), cfg)
        return None if None in (x, g, d) else 100 * (d - x) / (d - g)

    def diffs(pat, s, task):
        x, u = probe_all.get(pat.format(s=s), {}).get(task), probe_all.get(a.und.format(s=s), {}).get(task)
        if not x or not u:
            return None
        return {int(k): 100 * (x[k]["metric"] - u[k]["metric"]) for k in x if k in u}

    def worst(pat, seeds, task):
        prof = {}
        for s in seeds:
            d = diffs(pat, s, task)
            if d is None:
                return None
            for k, v in d.items():
                if 2 <= k <= 28:
                    prof.setdefault(k, []).append(v)
        return min(sum(v) / len(v) for v in prof.values()) if prof else None

    def fmt(x, digits=1, sign=True):
        return "--" if x is None else f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"

    arms = [("Generation only", a.gen), ("Dense, w=1", a.dense)]
    arms += [tuple(x.split("=", 1)) for x in a.arm]
    head = (f"{'arm':28s} {'n':>2s} {'rec. scale 1':>13s} {'rec. scale 4':>13s} {'dNLL':>6s} {'L28':>6s} {'worst':>6s} "
            f"{'IN worst':>8s} {'gen share all/shallow/deep (%)':>31s} {'rho':>6s}")
    print(head)
    print("-" * len(head))
    for name, pat in arms:
        seeds = [s for s in a.seeds if fid(pat.format(s=s), 1) is not None]
        r1 = [rec(pat, s, 1) for s in seeds]
        r4 = [rec(pat, s, 4) for s in seeds]
        nll = [final_nll(a.runs_root, pat.format(s=s)) for s in seeds]
        und_nll = [final_nll(a.runs_root, a.und.format(s=s)) for s in seeds]
        dn = [x - u for x, u in zip(nll, und_nll) if x is not None and u is not None]
        l28 = [(diffs(pat, s, "coco") or {}).get(28) for s in seeds]
        l28 = [x for x in l28 if x is not None]
        sh = [share(a.runs_root, pat.format(s=s)) for s in seeds]
        sh = [x for x in sh if x is not None]
        shs = "--" if not sh else "/".join(
            "--" if any(x[i] is None for x in sh) else f"{sum(x[i] for x in sh) / len(sh):.1f}" for i in range(3))
        rh = [rho(a.runs_root, pat.format(s=s)) for s in seeds]
        rh = [x for x in rh if x is not None]
        print(f"{name:28s} {len(seeds):2d} {ci(r1):>13s} {ci(r4):>13s} "
              f"{fmt(sum(dn) / len(dn) if dn else None, 2):>6s} {fmt(sum(l28) / len(l28) if l28 else None):>6s} "
              f"{fmt(worst(pat, seeds, 'coco')):>6s} {fmt(worst(pat, seeds, 'in100')):>8s} {shs:>31s} "
              f"{fmt(sum(rh) / len(rh) if rh else None, 1, False):>6s}")


if __name__ == "__main__":
    main()
