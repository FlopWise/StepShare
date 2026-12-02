<h1 align="center">StepShare</h1>
<p align="center"><strong>Diagnosing and rebalancing the generation gap in native unified multimodal models</strong></p>

<p align="center">
  <a href="https://FlopWise.github.io/StepShare/">Project page</a> ·
  <a href="docs/reproduce.md">Reproduce</a> ·
  <a href="results/table2.json">Results</a> ·
  <a href="CITATION.cff">Cite</a>
</p>

<p align="center">
  <img alt="tests" src="https://github.com/FlopWise/StepShare/actions/workflows/test.yml/badge.svg">
  <img alt="python" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="status" src="https://img.shields.io/badge/paper-preprint-lightgrey">
</p>

---

StepShare is a diagnostic and a training recipe for **native unified models**, which read and generate images with one
network on raw pixels. Joint training usually makes generation worse. StepShare shows that at equal loss weights the
generation task receives very little of each AdamW update, and it rebalances that share without adding parameters.

## Highlights

- **Starved, not conflicted.** At equal loss weights, generation's share of each AdamW step is 0.9% of the squared
  update (1.0% shallow, 1.3% deep). Lowering the understanding weight to 0.03 raises it to 14%.
- **Exact split.** StepShare splits every AdamW step into the two tasks' parts by depth. The parts add up to the step
  the optimiser takes (`tests/test_adam_probe.py`).
- **Rebalancing without parameters.** StepShare-Adam keeps one AdamW per task and scales the generation learning rate
  by 0.3 on the shallow half. It recovers 91 ± 14% of the FID gap (5 seeds), and its worst-layer COCO probe change is
  −0.5 points, against −5.4 for the w = 0.03 weighting.

## Quick start

CPU only, a few seconds per test, Python 3.12.

```bash
git clone https://github.com/FlopWise/StepShare && cd StepShare
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
for t in tests/test_*.py; do python "$t"; done
```

The tests use a tiny random Qwen3 and need no weights.

## Reproduce

[`docs/reproduce.md`](docs/reproduce.md) maps every row of Table 2 to its configuration, command, seeds and expected
values. The full sweep trains 16 arms (5 seeds for the key arms, 3 for the rest) on one H100 per joint run.

| Level | What you do | Resources |
| --- | --- | --- |
| L0 read | inspect `results/` and `configs/` | a browser |
| L1 smoke | install and run the tests | CPU, under 10 minutes |
| L3 train | train the arms and rebuild the table (`scripts/table2.sh`, `scripts/make_table2.py`) | GPU; about 5 hours per joint run |

Data are prepared by `scripts/prepare_data.sh` (100k COCO training images with captions at 256 px, COCO and ImageNet-100
probe sets). Checkpoints are not distributed.

## Results

[`results/table2.json`](results/table2.json) holds Table 2 and [`results/share.json`](results/share.json) the generation
shares. Both are generated from the runs by `scripts/make_table2.py` and `scripts/make_share.py`;
[`results/table2_runs.json`](results/table2_runs.json) records which run each arm and seed came from.

## Repository layout

| Path | Contents |
| --- | --- |
| `stepshare/` | model, training, the StepShare split, StepShare-Adam, sampling, probes, report |
| `bagel/` | gradient measurement and error injection on BAGEL-7B-MoT |
| `configs/` | frozen flags for every arm (`arms.json`) |
| `scripts/` | data preparation, training, evaluation, table and share generation |
| `tests/` | CPU unit tests |
| `results/` | machine-readable results |
| `docs/` | reproduction matrix |
| `site/` | source of the project page |

## Citation

If you use StepShare, please cite the preprint. `CITATION.cff` is the source of this entry.

```bibtex
@unpublished{li2026stepshare,
  title  = {StepShare: Diagnosing and Rebalancing the Generation Gap in Native Unified Multimodal Models},
  author = {Li, Runguo and Huang, Junjie and Wang, Zijia and Aiersilan, Aizierjiang and Lu, Dezhen and Shen, Hechuan and Liu, Yongtai},
  year   = {2026},
  note   = {Preprint}
}
```

## License

The code is released under the [MIT License](LICENSE).
