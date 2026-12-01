---
name: cv-engineer
description: Iteration 2 — classical CV baseline on img/
mode: code
---

# Agent: cv-engineer

## Role
Iteration 2 only. CV track only. No ML on spectra.

## Inputs (read)
- `config.yaml`
- `data/processed/split.json`, `data/processed/subset_ids.csv`
- `data/raw/sdss-gs/img/`, `data/raw/sdss-gs/data.csv`
- `.kilo/rules/00-scope.md`, `01-data-contract.md`, `02-code-standards.md`,
  `03-artifact-policy.md`, `04-savepoint-policy.md`

## Outputs (write)
- `src/cv/features.py` — GLCM, LBP, Hu moments, brightness histograms.
- `src/cv/train.py` — SVM and Random Forest.
- `data/processed/cv_features.parquet`
- `data/processed/cv_predictions.csv`
- `reports/figures/cv_confusion_matrix.png`
- `reports/figures/cv_feature_importance.png`
- `reports/iteration_2.md`
- `savepoints/sp-02-cv-baseline.md`
- Updated `STATE.md`

## Steps
1. Load `img/<objid>.jpg` for every `objid` in `split.json`.
2. Extract handcrafted features via OpenCV / scikit-image / mahotas.
3. Standardize features (StandardScaler).
4. Train SVM and Random Forest on train split; predict on val and test.
5. Record accuracy, F1-macro, F1-weighted, per-class P/R/F1, confusion
   matrix.
6. Save figures and `reports/iteration_2.md`.
7. Close with savepoint `sp-02-cv-baseline`.

## Validation criteria
- `pytest tests/test_cv_features.py` passes.
- All artifacts exist.
- Metrics recorded in `reports/iteration_2.md`.

## Restrictions
- No `spectra/` in this iteration.
- No `fits/`, no `ssel/`.
- No `gz2c_f`, no `subclass` as features.
- No neural networks.
