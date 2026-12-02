# Reproducing StepShare

Every row of the main table is one arm (a training configuration) run for several seeds and evaluated with the same
scripts. The flags of each arm are frozen in `configs/arms.json`; `scripts/train.sh NAME SEED` runs one arm.

## Settings shared by all arms

From `configs/arms.json` (`shared`) and `scripts/train.sh`:

- Backbone: Qwen3-0.6B (`Qwen/Qwen3-0.6B`); Qwen3-1.7B for the `xl_` arms.
- 9000 steps, batch 32, AdamW at learning rate 1e-4, 200 warm-up steps, cosine decay, gradient clip 1.0.
- Generation: flow matching with clean-image prediction (`--pred x`), logit-normal noise level (μ = 0.8, σ = 0.8),
  caption dropout 0.1.
- Understanding: caption likelihood on the same images.
- Data: 100k COCO training images, 5 captions each, 256 px (`coco256_100k_5cap`).
- Evaluation: 5000 FID samples, 50 Euler steps, guidance 1 and 4; COCO and ImageNet-100 linear probes at every layer.

## Table 2 rows

Seeds: five for the key arms (`gen`, `und`, `joint`, `joint_w003`, `task`, `task_w003`, `ssadam`), three for the rest.
Hardware: one H100 for a joint run (under five hours); generation-only runs fit on one 48 GB GPU.

| Row (Table 2) | Arm | Command | Seeds | Recovery, scale 1 / 4 (%) | ΔNLL | COCO L28 / worst | IN-100 worst | Run status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense, w = 1 (reference) | `joint` | `scripts/train.sh joint SEED` | 0–4 | — | 0.00 | −0.2 / −0.5 | −0.3 | TODO: map run ids |
| Dense, w = 0.1 | `joint_w01` | `scripts/train.sh joint_w01 SEED` | 0–2 | 68 ± 18 / 60 ± 31 | 0.00 | +0.1 / −2.8 | −2.6 | TODO: map run ids |
| Dense, w = 0.03 | `joint_w003` | `scripts/train.sh joint_w003 SEED` | 0–4 | 82 ± 12 / 78 ± 10 | 0.00 | +0.3 / −5.4 | −5.1 | TODO: map run ids |
| Dense, w = 0.01 | `joint_w001` | `scripts/train.sh joint_w001 SEED` | 0–2 | 95 ± 9 / 90 ± 26 | 0.00 | −1.4 / −7.1 | −6.4 | TODO: map run ids |
| Task routing, w = 1 | `task` | `scripts/train.sh task SEED` | 0–4 | 60 ± 22 / 29 ± 48 | 0.00 | +0.4 / +0.1 | −0.1 | TODO: map run ids |
| Task routing, w = 0.1 | `task_w01` | `scripts/train.sh task_w01 SEED` | 0–2 | 80 ± 17 / 73 ± 19 | 0.00 | +0.7 / −1.7 | −1.1 | TODO: map run ids |
| Task routing, w = 0.03 | `task_w003` | `scripts/train.sh task_w003 SEED` | 0–4 | 93 ± 5 / 96 ± 5 | −0.01 | −0.2 / −2.9 | −2.8 | TODO: map run ids |
| Per-loss clipping | `per_loss` | `scripts/train.sh per_loss SEED` | 0–2 | 60 ± 23 / 51 ± 17 | −0.01 | +0.2 / −1.9 | −2.1 | TODO: map run ids |
| Per-task normalised gradients | `per_task_norm` | `scripts/train.sh per_task_norm SEED` | 0–2 | 90 ± 10 / 86 ± 12 | +0.01 | −0.8 / −3.8 | −3.7 | TODO: map run ids |
| Per-task Adam | `per_task_adam` | `scripts/train.sh per_task_adam SEED` | 0–2 | 92 ± 9 / 97 ± 5 | 0.00 | +0.2 / −3.6 | −3.2 | TODO: map run ids |
| Modality routing | `modal` | `scripts/train.sh modal SEED` | 0–2 | 78 ± 55 / 65 ± 16 | +0.05 | in supplement | — | TODO: map run ids |
| Depth allocation 1 / 0.03 | `depth_1_003` | `scripts/train.sh depth_1_003 SEED` | 0–2 | 72 ± 28 / 61 ± 8 | −0.02 | −0.2 / −0.3 | +0.3 | TODO: map run ids |
| Depth allocation 0.3 / 0.03 | `depth_03_003` | `scripts/train.sh depth_03_003 SEED` | 0–2 | 84 ± 52 / 75 ± 6 | −0.01 | +0.5 / −0.2 | −0.3 | TODO: map run ids |
| Depth allocation 0.03 / 1 | `depth_003_1` | `scripts/train.sh depth_003_1 SEED` | 0–2 | 61 ± 23 / 44 ± 45 | +0.01 | −0.6 / −6.9 | −6.0 | TODO: map run ids |
| **StepShare-Adam** | `ssadam` | `scripts/train.sh ssadam SEED` | 0–4 | **91 ± 14 / 89 ± 8** | +0.01 | −0.1 / **−0.5** | **−0.4** | TODO: map run ids |

Generation-only (`gen`) and understanding-only (`und`) runs are the two references of the recovery; they are trained
for seeds 0–4 with the same settings.

Numbers are the paper's Table 2 (`n` seeds, mean ± 95% t interval). `scripts/table2.sh` re-derives them from the runs.

Evaluation of a set of arms and the table itself:

```bash
bash scripts/table2.sh   # trains and evaluates every arm; prints the report
```

`stepshare/report.py` prints, for each arm: recovery R (paired by seed, 95% t interval), ΔNLL, the COCO probe
difference at layer 28 and its worst layer, the ImageNet-100 worst layer, the generation share of the AdamW step, and
the training-average gradient ratio.

## Status

- Code: the files in `stepshare/`, `bagel/`, `scripts/`, `tests/` are the ones used for every reported result.
- Configurations: `configs/arms.json` lists all 25 arms.
- Tests: all six CPU tests pass on Python 3.12 (`tests/test_*.py`).
- Results: the per-run metrics are not yet exported into `results/`. Mapping the cluster run directories to the arm
  names above is the open step; until it is done, the numbers in the table above are the paper's, not re-derived.
- Checkpoints: not distributed here.
