# 03 — Artifact policy

## Where artifacts go
- Processed data, splits, features: `data/processed/` (gitignored).
- Models: `data/processed/models/` (gitignored).
- Figures for README and reports: `reports/figures/` (committed).
- Per-iteration markdown reports: `reports/iteration_N.md` (committed).
- Savepoint files: `savepoints/sp-NN-<slug>.md` (committed).

## Required figures per iteration
- Iteration 1: none.
- Iteration 2: CV confusion matrix, CV feature importance.
- Iteration 3: ML confusion matrix, ML feature importance, example spectra.
- Iteration 4: CV vs ML comparison bar chart, per-class F1 heatmap.
- Iteration 5: Mermaid pipeline in README, Streamlit screenshot.

## Filenames
- Figures: lowercase, snake_case, `.png`, 150 dpi minimum.
- Reports: `iteration_<N>.md`, English only.
- Savepoints: `sp-NN-<slug>.md`, English only.

## What MUST NOT happen
- Committing `data/raw/` or `data/processed/` to git.
- Committing figures larger than 500 KB unless they are in the README.
- Committing `data/raw/sdss-gs/fits/` or `data/raw/sdss-gs/ssel/`.
- Copying or converting files from `fits/` or `ssel/` into
  `data/processed/`.
