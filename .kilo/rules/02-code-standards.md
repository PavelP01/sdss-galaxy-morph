# 02 — Code standards

## Allowed libraries
- Python stdlib
- numpy, pandas, scipy, scikit-learn
- opencv-python, scikit-image, mahotas (for GLCM, LBP, Hu, Zernike)
- astropy (for FITS)
- matplotlib, seaborn (for figures)
- streamlit
- pytest

## Forbidden
- torch, tensorflow, keras, jax, transformers
- Any auto-ML library (auto-sklearn, TPOT, etc.)
- Any library that downloads data without a pinned version

## Style
- All scripts under `src/` are importable modules with
  `if __name__ == "__main__":` blocks for direct execution.
- Every script writes outputs to `data/processed/` or `reports/` —
  never mutates `data/raw/`.
- Random seeds: read from `config.yaml`, passed explicitly.
- Type hints on public functions.
- No notebooks in `src/`; notebooks only in `notebooks/` (for EDA,
  not for the pipeline).

## Reproducibility
- All models trained with fixed seed from `config.yaml`.
- All splits serialized to `data/processed/split.json` and re-loaded
  (not regenerated) by subsequent iterations.
