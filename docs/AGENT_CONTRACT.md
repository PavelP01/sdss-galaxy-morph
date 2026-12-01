# Agent contract — inter-iteration interfaces

Every agent runs in a new session, reads `STATE.md` first, executes
exactly one iteration, closes with a savepoint, stops.

## Data produced by iteration 1 (for iter 2 and 3)
- `data/processed/subset_ids.csv` — `objid` column only, 1 000 rows.
- `data/processed/split.json` — `{train: [...], val: [...], test: [...]}`.
- Spectrum file extension recorded in `savepoints/sp-01-data-validated.md`.

## Predictions produced by iteration 2 (for iter 4)
`data/processed/cv_predictions.csv` columns:
- `objid`
- `y_true`
- `y_pred_svm`, `y_pred_rf`
- `proba_svm`, `proba_rf` (optional, JSON strings)

## Predictions produced by iteration 3 (for iter 4)
`data/processed/ml_predictions.csv` columns:
- `objid`
- `y_true`
- `y_pred_svm`, `y_pred_rf`, `y_pred_gb`

## Inputs expected by iteration 4
- `cv_predictions.csv`, `ml_predictions.csv`, `split.json`, `data.csv`.
- Must NOT retrain models.

## Inputs expected by iteration 5
- `cv_predictions.csv`, `ml_predictions.csv`, all figures from iters 2–4.
- Must NOT retrain models, must NOT add new data.

## Universal invariants
- `objid` is the join key across all modalities.
- All models use seed from `config.yaml`.
- All metrics reported in `reports/iteration_N.md`.
