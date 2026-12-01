# SDSS Galaxy Subset (Zenodo) — Dataset Specification

Reference document for the project. Keep in sync with `config.yaml`.

## 1. Source
- Platform: Zenodo
- Record: `10.5281/zenodo.6393488`
- Version: `v0.0.3` (60 247 objects total)
- License: CC BY 4.0
- Upstream: Sloan Digital Sky Survey (SDSS)
- Construction: `class == 'GALAXY'` from SDSS spectroscopic catalog;
  images via SkyServer DR16 API + ImageCutter; spectra trimmed to
  4000–9000 Angstrom.
- Full archive size: ~4.1 GB.

## 2. Structure
- `data.csv` — metadata table, one row per object.
- `img/` — RGB JPEGs, 150×150, `<objid>.jpg`. Used by CV track.
- `spectra/` — 1D spectra, FITS (verify in iter 1), `<objid>.fits`.
  Used by ML track.
- `fits/` — **EXCLUDED**. Do not read, copy, convert, or reference.
- `ssel/` — **EXCLUDED**. Do not read, copy, convert, or reference.

## 3. Metadata (data.csv)
- `objid`, `ra`, `dec`, `mjd`, `plate`, `tile`, `fiberid`, `run`,
  `rerun`, `camcol`, `field`
- `class` (always GALAXY), `subclass` (**prohibited as feature**)
- `modelMag_u/g/r/i/z` — photometry
- `redshift`, `stellarmass`, `w1mag`–`w4mag`
- `gz2c_s` — **only target variable** (23 classes)
- `gz2c_f` — **prohibited as feature**; allowed only for error analysis
  in iter 4

Missing values expected in `gz2c_s`, `stellarmass`, `w1mag`–`w4mag`.
Objects with empty `gz2c_s` are dropped.

## 4. Task (Option A — selected)
Global question: compare CV (images) vs ML (spectra) on the same target
`gz2c_s`. Option B (regression) is rejected.

### 4.A.1 Mandatory spectrum format check (iter 1)
1. Open 5 files in `spectra/`; detect format.
2. FITS → continue.
3. Unambiguous non-FITS (CSV wavelength/flux, NPZ wave/flux) → convert
   to FITS, record rule in savepoint.
4. Ambiguous → STOP, write `reports/blocker_iteration_1.md`, do not tag.

### 4.A.2 CV track
- Models: SVM, Random Forest.
- Features from `img/`: GLCM, LBP, Hu moments, Zernike moments,
  brightness histograms.
- StandardScaler for SVM.

### 4.A.3 ML track
- Models: SVM, Random Forest, Gradient Boosting.
- Features from `spectra/`: flux stats, line widths/depths.
- Optional tabular add-ons: `redshift`, `stellarmass`, `modelMag_*`,
  `w1mag`–`w4mag` (must NOT replace spectra).
- StandardScaler for SVM.

### 4.A.4 Metrics
- accuracy, F1-macro, F1-weighted, per-class P/R/F1, confusion matrix.

### 4.A.5 Comparison (iter 4)
- CV vs ML table (F1-macro, F1-weighted).
- Per-class F1 heatmap.
- Written conclusion.
- `gz2c_f` may be used for error analysis only.

## 5. Rollback baseline (sp-01-data-validated)
- v0.0.3 in `config.yaml`.
- `data/raw/sdss-gs/` extracted.
- Schema verified: `objid`, `gz2c_s`, `redshift`, `stellarmass`,
  `modelMag_*`.
- 1 000 objects (seed 42), all with non-empty `gz2c_s`.
- All 1 000 objects have `img/<objid>.jpg` and `spectra/<objid>.<ext>`.
- Split 700/150/150 stratified by `gz2c_s`, saved to
  `data/processed/split.json`.
- `fits/` and `ssel/` untouched.

Any deviation → rollback and re-run from this spec.
