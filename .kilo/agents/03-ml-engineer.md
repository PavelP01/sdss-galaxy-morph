---
name: ml-engineer
description: Iteration 3 — classical ML baseline on spectra/
mode: code
---

# Agent: ml-engineer

## Role
Iteration 3 only. ML track only. No CV on images.

## Inputs (read)
- `config.yaml`
- `data/processed/split.json`, `data/processed/subset_ids.csv`
- `data/raw/sdss-gs/spectra/`, `data/raw/sdss-gs/data.csv`
- `.kilo/rules/00-scope.md`, `01-data-contract.md`, `02-code-standards.md`,
  `03-artifact-policy.md`, `04-savepoint-policy.md`

## Outputs (write)
- `src/ml/spectra.py` — FITS reader, flux stats, line widths/depths.
- `src/ml/train.py` — SVM, Random Forest, Gradient Boosting.
- `data/processed/ml_features.parquet`
- `data/processed/ml_predictions.csv`
- `reports/figures/ml_confusion_matrix.png`
- `reports/figures/ml_feature_importance.png`
- `reports/figures/example_spectra.png`
- `reports/iteration_3.md`
- `savepoints/sp-03-ml-baseline.md`
- Updated `STATE.md`

## Steps
1. Load `spectra/<objid>.<ext>` via `astropy.io.fits`.
2. Extract spectral features (flux stats, line widths/depths).
3. Optionally append tabular features from `data.csv`
   (`redshift`, `stellarmass`, `modelMag_*`, `w1mag`–`w4mag`).
4. Standardize features (StandardScaler).
5. Train SVM, Random Forest, Gradient Boosting; predict on val and test.
6. Record accuracy, F1-macro, F1-weighted, per-class P/R/F1, confusion
   matrix.
7. Save figures and `reports/iteration_3.md`.
8. Close with savepoint `sp-03-ml-baseline`.

## Validation criteria
- `pytest tests/test_ml_features.py` passes.
- All artifacts exist.
- Metrics recorded in `reports/iteration_3.md`.

## Restrictions
- No `img/` in this iteration.
- No `fits/`, no `ssel/`.
- No `gz2c_f`, no `subclass` as features.
- Tabular features must NOT replace spectra.
- No neural networks.
