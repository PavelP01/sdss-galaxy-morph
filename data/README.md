# Data: how the sample was assembled

The dataset in this directory was **built by code, not downloaded ready-made**
(`src/build_sample.py`, spec v3.0). Three independent public sources are
cross-matched into one multimodal sample:

| Role | Source | Access |
|------|--------|--------|
| Morphology labels | Galaxy Zoo 2, Hart et al. 2016 debiased table (`gz2_hart16`) | `https://gz2hart.s3.amazonaws.com/gz2_hart16.fits.gz` |
| Spectra + redshift | SDSS DR16 spec-lite FITS (`specObj` via SkyServerWS, files via SAS) | `data.sdss.org/sas/dr16` |
| Images | SDSS DR16 JPEG cutouts 150x150 (SkyServerWS ImgCutout) | `skyserver.sdss.org/dr16/SkyServerWS/ImgCutout` |

Please cite: Willett et al. (2013), Hart et al. (2016), and SDSS DR16
when reusing this data.

## Label rule (4 classes)

Derived from the GZ2 decision tree using **debiased vote fractions**,
threshold `c = 0.5` (config `labels.min_confidence`):

1. Drop objects with `< 20` classifications or artifact vote `>= 0.5`.
2. **Irr** — "odd" vote `>= c` AND "irregular" vote `>= c`
   (tree: `t06_odd`, `t08_odd_feature_a22_irregular`).
3. **E** — "smooth" vote `>= c` AND ("completely round" + "in between")
   `>= c` (tree: `t01_smooth`, `t07_rounded`).
4. **Edge** — "features/disk" `>= c` AND "edge-on" `>= c`
   (tree: `t01_features`, `t02_edgeon`).
5. **S** — "features/disk" `>= c`, not edge-on, "spiral arms" `>= c`
   (tree: `t04_spiral`).

Objects failing every branch are discarded as uncertain. Classes are
balanced by stratified sampling, `seed = 42`.

## Selection cuts

- member of all three sources (labels + spectrum + image),
- `0.005 < z < 0.2` (needed for the rest-frame wavelength coverage),
- `snMedian >= 5` (SDSS spectrum quality),
- coordinate cross-match within 1 arcsec,
- exactly `n_per_class` objects per class after download validation.

## Files

- `sample.csv` — one row per object: `objid` (SDSS DR7 id from GZ2),
  `ra`, `dec`, `z`, `label`, `plate`, `mjd`, `fiber`, `run2d`,
  `sn_median`, and the GZ2 vote fractions used by the label rule.
- `img/<objid>.jpg` — 150x150 JPEG cutout (SkyServerWS ImgCutout).
- `spectra/<objid>.fits` — SDSS DR16 spec-lite FITS (COADD HDU:
  `flux`, `loglam`, `ivar`).
- `gz2_hart16.fits.gz` — the raw GZ2 label table (gitignored, ~67 MB,
  download once via the URL above).

## Processed features

Step 2 writes two matrices keyed only by `objid`; labels, vote fractions,
coordinates, redshift, and all other metadata are excluded:

- `processed/features_cv.csv` — 70 image features per object:
  10 normalized uniform-LBP bins (`P=8`, `R=1`), 32 GLCM values (four
  properties at distances 1/2 and angles 0/45/90/135 degrees), seven raw
  Hu moments, a normalized 16-bin brightness histogram, and brightness
  quantiles 10/25/50/75/90. JPEGs are decoded to uint8 grayscale; RGB is
  not used.
- `processed/features_spectra.csv` — 20 spectrum features per
  object: five flux quantiles plus standard deviation, skew, and kurtosis;
  four broad-window continuum ratios and Dn4000; seven relative line-flux
  measurements. For each line the feature is
  `(mean(line window) - median(two sidebands)) / abs(median(sidebands))`.
  Line windows are center +/-25 A, with adjacent 40 A sidebands.

Spectra are median-normalized after the rest-frame transformation
`lambda_rest = 10**loglam / (1 + z)` and linearly resampled to the inclusive
3750–7500 A grid at 1 A spacing. Non-finite COADD pixels are omitted. At
low redshift the SDSS blue edge can begin above 3750 A in the rest frame;
these short uncovered grid edges use the nearest finite flux value rather
than discarding an otherwise valid object. Inverse variance is never a
feature. All parameters are recorded in `config/config.yaml`; regenerate both matrices
with `python src/make_features_cv.py` and
`python src/make_features_spectra.py`.

## Split and model inputs

Step 3 writes `processed/split.json`: a two-stage stratified 70/15/15 split
with `seed = 42` (420 train, 90 validation, 90 test objects). Models are fit
on train only, selected by validation F1-macro, and evaluated on test without
refitting. SVC pipelines include `StandardScaler`; SVC and Random Forest use
`class_weight = 'balanced'`, with all other sklearn hyperparameters at their
defaults. HistGradientBoosting is used only for the spectrum track. No HPO is
performed.

Run `python src/train.py` followed by `python src/compare.py` to regenerate
the split, selected pipelines (`models/image.joblib` and
`models/spectrum.joblib`), all candidate metrics and confusion matrices,
per-object test predictions, and `reports/comparison.md`.

## Demo artifacts

Step 4 writes `processed/demo_examples.json`: the first three test objects per
true class in persisted split order, with their objids and both saved model
predictions. This is also the only object list exposed by the Streamlit app.
The same script deterministically selects the first three cross-track test
disagreements and generates `prediction_gallery.png`, `disagreements.png`, and
`spectrum_examples.png` under `reports/figures/`. Counts are fixed in
`config.demo`; no objects are manually selected. Regenerate with
`python -m src.make_demo`, then run `streamlit run app/streamlit_app.py`.

## Build numbers (actual run, 2026-12-09)

Environment: Python 3.12.3 (spec allows >= 3.11), pandas 3.1.2,
astropy 8.0.3.

- GZ2 table rows: **239 695** (Hart+16); after vote/artifact cuts: 239 667
- label counts after the rule: S 90 066, E 89 663, Edge 20 295, Irr 2 940
- candidate pool: 2 400 (600 per class, seed 42)
- DR16 cross-match: 2 387 / 2 400 candidates matched (99.5%),
  2 359 within 1 arcsec
- after cuts `0.005 < z < 0.2`, `snMedian >= 5`: 2 339
  (S 591, Edge 590, E 584, Irr 574)
- selected: **600 objects (150 per class)**
- downloads: 600/600 spectra (SAS), 600/600 JPEGs (ImgCutout), 0 failures
- all spectra are from the original SDSS pipeline (redux `26`)
- redshift range of the sample: 0.0104 .. 0.1943
- validation: `pytest tests/` - 9 passed

Note on class balance: Irr is the smallest source pool (2 940 labeled
objects) but comfortably covers the 150-per-class quota.
