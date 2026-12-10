# Image versus spectrum baselines

## Experimental setup

The 600 objects are divided into 420 train, 90 validation, and 90 test
objects with a two-stage stratified split (`seed = 42`). Each model is fit on
train only. Selection uses validation F1-macro; the test metrics below are
reported only for the held-out test set. SVC pipelines include
`StandardScaler`. SVC and Random Forest use `class_weight = 'balanced'`;
other estimator hyperparameters remain at their sklearn defaults. No HPO is
performed.

| Track | Selected model | Validation F1-macro | Test accuracy | Test F1-macro | Test F1-weighted |
| --- | --- | --- | --- | --- | --- |
| Image | Random Forest | 0.5012 | 0.4333 | 0.4298 | 0.4311 |
| Spectrum | HistGradientBoosting | 0.6846 | 0.6556 | 0.6502 | 0.6509 |

![Test-set track comparison](figures/track_comparison.png)

## Per-class results

| Track | E | S | Edge | Irr |
| --- | --- | --- | --- | --- |
| Image | 0.5600 | 0.3404 | 0.4000 | 0.4186 |
| Spectrum | 0.5854 | 0.5333 | 0.6977 | 0.7843 |

![Per-class F1 heatmap](figures/per_class_f1_heatmap.png)

## Error analysis

- **Image:** largest error groups — S -> Irr: 7, Edge -> S: 6, Irr -> E: 6. The lowest per-class F1 is S (0.3404). [Confusion matrix](figures/image_random_forest_test_confusion.png).
- **Spectrum:** largest error groups — E -> S: 6, S -> Edge: 4, S -> Irr: 4. The lowest per-class F1 is S (0.5333). [Confusion matrix](figures/spectrum_hist_gradient_boosting_test_confusion.png).
- The two tracks disagree on **56/90**
  test objects (62.2%). Among these disagreements, only
  the image track is correct for 16, only
  the spectrum track for 36, and neither
  for 4.
- **Spectrum** has the higher test F1-macro by
  **0.2204** over image. This is
  an observational result on one 90-object test set, without significance
  testing or feature ablation. Dn4000 and emission-line strengths are
  physically plausible links between spectra and morphology, but these
  baselines alone do not establish which features cause the difference.

## Reproduce

```bash
python src/train.py
python src/compare.py
```

All candidate metrics and 4x4 confusion matrices are in `reports/metrics/`
and `reports/figures/`. The selected pipelines are `models/image.joblib` and
`models/spectrum.joblib`; per-object test predictions are in
`reports/metrics/test_predictions.csv`.
