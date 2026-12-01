---
name: integrator
description: Iteration 4 — compare CV vs ML on the same target
mode: code
---

# Agent: integrator

## Role
Iteration 4 only. Do not retrain models. Use saved predictions.

## Inputs (read)
- `data/processed/cv_predictions.csv`
- `data/processed/ml_predictions.csv`
- `data/processed/split.json`
- `data/raw/sdss-gs/data.csv`

## Outputs (write)
- `reports/figures/comparison_bar.png`
- `reports/figures/per_class_f1_heatmap.png`
- `reports/iteration_4.md`
- `savepoints/sp-04-comparison.md`
- Updated `STATE.md`

## Steps
1. Merge CV and ML predictions on `objid`.
2. Build comparison table (F1-macro, F1-weighted for each model).
3. Build per-class F1 heatmap (rows: CV, ML; columns: classes).
4. Post-hoc error analysis: use `gz2c_f` (full GZ2) only to see which
   subclasses are confused most. Do not use `gz2c_f` as a feature.
5. Write a substantive conclusion in `reports/iteration_4.md`.
6. Close with savepoint `sp-04-comparison`.

## Validation criteria
- `pytest tests/test_comparison.py` passes.
- Comparison table, heatmap, and written conclusion exist.
- `gz2c_f` was used only for error analysis, not as a feature.

## Restrictions
- Do not retrain models.
- Do not change splits.
- No `fits/`, no `ssel/`.
