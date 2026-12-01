# 00 — Scope

## In scope
- Loading the SDSS Galaxy Subset v0.0.3 from Zenodo.
- Building a reproducible 70/15/15 split stratified by `gz2c_s`.
- Classical CV feature extraction from `img/` (GLCM, LBP, Hu moments).
- Classical ML feature extraction from `spectra/` (FITS).
- Training SVM / Random Forest / Gradient Boosting via scikit-learn.
- Comparing CV vs ML performance on the same target (`gz2c_s`).
- A Streamlit demo on pre-loaded examples.
- A recruiter-facing README with a colorful Mermaid pipeline.

## Out of scope
- Neural networks of any kind.
- Any dataset other than SDSS Galaxy Subset v0.0.3.
- Any change to `data/raw/`.
- Interactive upload of user data in Streamlit.
- Deployment, CI/CD, MLOps tooling.
- Hyperparameter search deeper than a short grid (max ~20 combinations
  per model).
- `fits/` and `ssel/` are excluded. Do not read, copy, convert, or
  reference them.
