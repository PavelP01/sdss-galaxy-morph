# Iteration Plan

Each section lists: objective, inputs, steps, validation criteria,
savepoint name.

## Iteration 1 — Data ingestion & validation
Objective: obtain a verified, reproducible 1 000-object subset with
70/15/15 split.
Savepoint: `sp-01-data-validated`.

## Iteration 2 — CV baseline
Objective: train SVM and Random Forest on handcrafted features from
`img/`, record metrics, produce confusion matrix and feature importance.
Savepoint: `sp-02-cv-baseline`.

## Iteration 3 — ML baseline
Objective: train SVM, Random Forest, Gradient Boosting on spectral
features from `spectra/` (+ optional tabular), record metrics, produce
confusion matrix, feature importance, example spectra.
Savepoint: `sp-03-ml-baseline`.

## Iteration 4 — Comparison
Objective: compare CV vs ML on the same target, produce comparison bar
chart and per-class F1 heatmap, write a substantive conclusion.
Savepoint: `sp-04-comparison`.

## Iteration 5 — Delivery
Objective: Streamlit demo on pre-loaded examples, README with Mermaid
pipeline and >= 4 figures, Reproducibility and Savepoints sections.
Savepoint: `sp-05-delivery`.
