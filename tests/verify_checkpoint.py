"""GPU check that a finished run still reproduces: reload its checkpoint, recompute the final
validation metrics and compare them with its metrics.jsonl. Used after moving runs, data or the environment.

Run: python tests/verify_checkpoint.py RUN_DIR DATA_ROOT   (from the repo root)
DATA_ROOT replaces the directory part of the data path recorded in the run's args.json.
"""
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "stepshare")
from probe import load_model  # noqa: E402
from train import encode, evaluate, to_pixels  # noqa: E402

TOL = 1e-3  # relative; results can differ slightly between GPU models

run, data_root = sys.argv[1:3]
a = json.load(open(os.path.join(run, "args.json")))
rec = [json.loads(line) for line in open(os.path.join(run, "metrics.jsonl"))][-1]
data = os.path.join(data_root, os.path.basename(os.path.normpath(a["data"])))

tok = AutoTokenizer.from_pretrained(a["lm"])
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
val_imgs = np.load(os.path.join(data, "val.npy"))[: a["n_val"]]
val_caps = json.load(open(os.path.join(data, "val_captions.json")))[: a["n_val"]]
ids, am = encode(tok, val_caps, a["max_txt"])

dev = torch.device("cuda")
model = load_model(run, a["lm"], dev)
ev = evaluate(model, to_pixels(val_imgs), ids, am, dev)

for key in ("und_nll", "gen_v_mse"):
    rel = abs(ev[key] - rec[key]) / abs(rec[key])
    print(f"{key}: recorded {rec[key]:.6f}, recomputed {ev[key]:.6f}, relative difference {rel:.2e}")
    assert rel < TOL, f"{key} does not reproduce"
print("checkpoint reproduces")
