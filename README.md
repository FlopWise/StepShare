<h1 align="center">StepShare</h1>
<p align="center"><em>Diagnosing and Rebalancing the Generation Gap in Native Unified Multimodal Models</em></p>

<p align="center">
  <a href="https://github.com/OWNER/REPO/blob/main/docs/reproduce.md">Reproduce</a> ·
  <a href="docs/results.md">Results</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#license">License</a>
</p>

> Placeholders (`OWNER`, `REPO`, the project homepage and the paper link) are filled once the repository
> location and the preprint are settled.

## At a glance

- **The gap is starvation, not conflict.** At equal loss weights, generation receives under 1% of the squared norm of
  each AdamW update in a native unified model (Qwen3-0.6B on raw 16-pixel patches). Its gradient is nearly orthogonal to
  understanding's, but about 100 times smaller.
- **StepShare measures the split.** It splits every AdamW step exactly into each task's contribution, by depth, and
  reports the generation share and the gradient ratio.
- **StepShare-Adam rebalances without new parameters.** A per-task AdamW with the generation learning rate scaled by
  0.3 on the shallow half closes 91% of the FID gap, with no hidden cost in intermediate-layer probes.

## Quick start

CPU only, a few seconds per test. Python 3.12.

```bash
git clone https://github.com/OWNER/REPO && cd REPO
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
for t in tests/test_*.py; do python "$t"; done
```

The tests use a tiny random Qwen3 and need no weights. `tests/test_adam_probe.py` checks that StepShare's two parts add
up to the step AdamW takes, both with one shared AdamW and with per-task AdamW.

## Reproduce

[`docs/reproduce.md`](docs/reproduce.md) lists every table row with its configuration, command, seeds, hardware and
expected value. Three levels:

| Level | What you do | Resources |
| --- | --- | --- |
| L0 read | inspect `results/` and `configs/` | browser |
| L1 smoke | install, run the tests | CPU, under 10 minutes |
| L3 train | train arms and evaluate (the Table 2 sweep) | 1 H100 per joint run, about 5 hours; 5 seeds for key arms |

Data (`scripts/prepare_data.sh`) streams 100k COCO training images with their captions at 256 px, the COCO probe sets
and ImageNet-100, and needs `DATA` and `RUNS` set. Checkpoints are not distributed in this repository.

## Layout

```
stepshare/   model, training, StepShare split, StepShare-Adam, sampling, probes, report
bagel/       gradient measurement and error injection on the released BAGEL-7B-MoT checkpoint
configs/     frozen flags for every arm (arms.json), generated from scripts/train.sh
scripts/     data preparation, one training run per arm, evaluation, the Table 2 sweep
tests/       CPU unit tests
docs/        reproduction matrix
results/     machine-readable results (filled from the runs; see docs/reproduce.md)
```

## Components

| Component | File |
| --- | --- |
| Native unified model, attention masks, task/noise/modality routing | `stepshare/model.py` |
| Joint training with separate backward passes per task | `stepshare/train.py` |
| StepShare: exact split of each AdamW step into the two tasks' parts, by depth | `stepshare/adam_probe.py` |
| StepShare-Adam: per-task AdamW, generation learning rate × β on the shallow half | `stepshare/balance.py` |
| FID (Inception-V3, 5000 samples, 50 Euler steps, guidance 1 and 4) | `stepshare/sample.py` |
| Layer-wise linear probes (COCO multi-label, ImageNet-100) | `stepshare/probe.py` |
| VQA v2 probe, caption retrieval | `stepshare/vqa_probe.py`, `stepshare/retrieval.py` |
| Recovery, ΔNLL, probe deficit, generation share, gradient ratio | `stepshare/report.py` |
| BAGEL-7B-MoT gradient measurement and band-wise error injection | `bagel/bagel_grad.py`, `bagel/band_value.py` |

## Citation

```bibtex
@unpublished{li2026stepshare,
  title  = {StepShare: Diagnosing and Rebalancing the Generation Gap in Native Unified Multimodal Models},
  author = {Li, Runguo},
  year   = {2026},
  note   = {Preprint}
}
```

`CITATION.cff` is the source of this entry and is updated when the preprint is posted.

## License

To be decided.
