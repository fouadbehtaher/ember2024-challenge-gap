# EMBER2024 Challenge-Set Gap: how much does a static PE malware classifier miss?

A reproducible study measuring how a standard static feature-based malware
classifier (LightGBM on thrember/EMBER features) degrades on the EMBER2024
**challenge set** - the evasive/packed malware split of the benchmark -
compared to ordinary test-period malware at the same operating point.

**Headline result:** at a threshold calibrated to 1% FPR on held-out
validation weeks, the baseline detector keeps **90.3%** recall on ordinary
test-period malware but only **41.6%** on the challenge set (3-seed means).
The challenge files are also cleanly separable from ordinary malware by a
second classifier (AUC 0.9956), i.e. the gap is a property of the data, not
label noise.

Author: **Fouad Beh Taher** (Arab Open University, Egypt)

## What is here

```
code/
  extract.py         pull EMBER2024 (HF: joyce8/EMBER2024) and vectorize to feat/*.npz
  run.py             baseline train/eval, one seed per invocation
  run_abl.py         feature-group ablation (drop one group, retrain)
  run_cap.py         data-volume curve (cap training samples per week)
  sep.py             challenge-vs-ordinary separability (adversarial validation)
  sep_feat.py        which feature groups drive that separability
  mit.py             mitigation: add a fraction of challenge files to training
  train_and_save.py  retrain baseline seed 0 and save models/model_seed0.txt
  predict.py         score one PE file with the released model (static only)
models/
  model_seed0.txt    the trained baseline booster (seed 0, best_iter 248)
results/             every metrics JSON produced by the runs, plus run logs
docs/                methods/related-work and results drafts feeding the paper
```

The extracted features (`feat/`, ~225 MB) are **not** committed; regenerate
them with `code/extract.py` (streams the dataset zips from Hugging Face,
no full download needed).

## Key results (all numbers from the committed `results/*.json`)

Baseline, 3 seeds (0/1/2), threshold = 1% FPR on validation weeks:

| Metric (seed mean)                  | Value  |
|-------------------------------------|--------|
| Ordinary test AUC                   | 0.9946 |
| Ordinary test recall @1% FPR        | 90.3%  |
| **Challenge-set recall @1% FPR**    | **41.6%** |
| Challenge-set recall @0.1% FPR      | 17.1%  |
| Challenge/train overlap             | 0 files |

- Training: 52,900 samples (46 weekly files, 1,150/week), validation: last
  weeks (6,900). Test: weekly files Sep-Nov 2024.
- Feature-group ablation: no single group explains the gap; the largest single-group
  drop (byte entropy) moves challenge recall from 38.9% to 30.0% (cap-600
  training, seed 0; 3-seed ablations in `results/abl3_*.json` agree).
- Data volume matters: capping training at 300/week drops challenge recall
  to 17.3%; at 600/week it is 38.9% (seed 0).
- Separability: a LightGBM classifier tells challenge files from ordinary
  malware at AUC 0.9956 +/- 0.0006 (3 reps, `results/sep_challenge_vs_ordinary.json`).
- Mitigation experiment (`code/mit.py`): adding a fraction of challenge
  files to training with family/identity held out - see committed outputs.

## Reproduce

```bash
pip install -r requirements.txt
python code/extract.py                 # builds ./feat/ (streams from HF)
python code/run.py 0                   # baseline, seed 0 (writes results_seed0.json)
python code/train_and_save.py          # retrains seed 0 -> models/model_seed0.txt
python code/predict.py some.exe        # score one PE (static analysis only)
```

`train_and_save.py` was verified to reproduce the recorded seed-0 metrics
exactly (test AUC 0.9945, test recall 0.8962, challenge recall 0.3693,
best_iter 248). `predict.py` was smoke-tested end-to-end.

## Scope and limitations

- Research artifact, **not** a production detector. At the shipped operating
  point it misses most challenge-set malware; that is the finding.
- Windows PE only (the Win32 splits of EMBER2024).
- EMBER2024 challenge-set composition (packers/families) is documented in
  the per-packer and per-family breakdowns inside each `results_seed*.json`.

## Data and attribution

Dataset: **EMBER2024** (Joyce et al., via
[Hugging Face `joyce8/EMBER2024`](https://huggingface.co/datasets/joyce8/EMBER2024)).
Features computed with the `thrember` library. This repo ships only derived
feature vectors' *regeneration code* and metrics - no EMBER2024 raw data is
redistributed. Please cite the EMBER2024 paper if you use this.

## Notes

Developed with AI-assistant tooling; every experiment was executed locally
and every reported number comes from a committed `results/*.json` produced
by the code above.

## License

Code: MIT (see LICENSE). EMBER2024 data remains under its own license/terms.
