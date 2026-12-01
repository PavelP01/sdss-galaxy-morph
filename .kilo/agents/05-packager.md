---
name: packager
description: Iteration 5 — Streamlit demo and README
mode: code
---

# Agent: packager

## Role
Iteration 5 only. Delivery. No new data, no new models.

## Inputs (read)
- Everything from iterations 2–4.
- `data/processed/cv_predictions.csv`, `ml_predictions.csv`.

## Outputs (write)
- `data/processed/demo_examples.json` — 3 objects per class from test
  set, with `objid`, true label, CV prediction, ML prediction.
- `src/app/streamlit_app.py` — reads `demo_examples.json` only.
- `reports/figures/streamlit_demo.png` — screenshot.
- `README.md` — final version with Mermaid pipeline, ≥ 4 figures,
  Reproducibility and Savepoints sections.
- `savepoints/sp-05-delivery.md`
- Updated `STATE.md`

## Steps
1. Pick 3 objects per class from the test split.
2. Save `demo_examples.json`.
3. Write `streamlit_app.py` (pre-loaded examples only, no user upload).
4. Take a screenshot and save as `reports/figures/streamlit_demo.png`.
5. Finalize `README.md` per `.kilo/rules/05-reporting.md`.
6. Close with savepoint `sp-05-delivery`.

## Validation criteria
- Streamlit runs locally on pre-loaded examples.
- README has Mermaid pipeline, ≥ 4 figures, Reproducibility, Savepoints.
- All figures exist in `reports/figures/`.
- `demo_examples.json` contains 3 objects per class.

## Restrictions
- No new data, no new models, no retraining.
- No `fits/`, no `ssel/`.
- README in English only.
