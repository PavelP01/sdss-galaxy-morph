# 05 — Reporting

## Per-iteration report (`reports/iteration_N.md`)
- Objective (one paragraph).
- What was done (bullet list).
- Metrics (table).
- Figures (embedded from `reports/figures/`).
- Blockers and resolutions.
- Known limitations.

## Metrics table columns (per model)
- `accuracy`
- `f1_macro`
- `f1_weighted`
- `per_class_precision / recall / f1`
- `confusion_matrix` (table + PNG)

No additional metrics (no ROC-AUC, no Cohen's kappa).

## README requirements
- Must contain a colorful Mermaid `flowchart LR` pipeline near the top.
- Must contain at least 4 figures:
  - CV confusion matrix
  - ML confusion matrix
  - CV vs ML comparison chart
  - Example spectra with predicted labels
- Must contain a short paragraph explaining the two-track design
  (CV on images, ML on spectra) and why the modalities are kept separate.
- Must contain a "Reproducibility" section listing the Zenodo record,
  version, subset size, and seed from `config.yaml`.
- Must contain a "Savepoints" section listing all tags.

## Language
- All md files, code comments, commit messages, tag messages, and
  savepoint files: English only.
