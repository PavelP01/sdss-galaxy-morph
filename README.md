# Galaxy Morphology: Spectra versus Images

Can the physics encoded in a galaxy spectrum recover the morphology seen in its
image? This project compares two deliberately independent classical machine
learning tracks on the same 600 SDSS galaxies. The image track uses only
handcrafted computer-vision features; the spectrum track uses only engineered
rest-frame spectral features. Neither track receives coordinates, redshift,
vote fractions, or the other track's inputs.

The sample is assembled by project code from Galaxy Zoo 2 and SDSS DR16 rather
than downloaded as a ready-made dataset. The final demo uses only held-out test
objects and exposes both correct predictions and mistakes.

## Data sources and cross-match

| Role | Public source | Used data |
| --- | --- | --- |
| Morphology labels | [Galaxy Zoo 2, Hart et al. 2016 debiased table](https://gz2hart.s3.amazonaws.com/gz2_hart16.fits.gz) | Debiased vote fractions and classification counts |
| Spectra and redshifts | [SDSS DR16](https://www.sdss.org/dr16/) | Spec-lite FITS `COADD` arrays and spectroscopic metadata |
| Images | [SDSS DR16 SkyServer](https://skyserver.sdss.org/dr16/) | 150 × 150 JPEG ImgCutout images |

```mermaid
flowchart LR
    A["Galaxy Zoo 2<br/>debiased morphology"]:::labels --> D["DR7 objid match<br/>RA/Dec fallback ≤ 1 arcsec"]:::join
    B["SDSS DR16<br/>spectra + redshift"]:::spectra --> D
    C["SDSS DR16<br/>JPEG cutouts"]:::images --> E["Download selected objects"]:::sample
    D --> E
    E --> F["600 galaxies<br/>150 per class"]:::sample
    classDef labels fill:#fff0b3,stroke:#9a6a00,color:#222;
    classDef spectra fill:#cce5ff,stroke:#286a9f,color:#222;
    classDef images fill:#e5d4ff,stroke:#7145a3,color:#222;
    classDef join fill:#ffe0cc,stroke:#a64d1a,color:#222;
    classDef sample fill:#d8f3dc,stroke:#287a45,color:#222;
```

The primary key is the SDSS DR7 `objid` supplied by GZ2. The DR16 catalog join
uses coordinates within 1 arcsec as a fallback/consistency check. Of 2,400
initial candidates, 2,387 matched DR16 and 2,359 matched within 1 arcsec.
Quality cuts left 2,339 candidates; stratified sampling with `seed = 42`
selected 600 objects. All 600 spectra and all 600 JPEGs downloaded successfully.
The complete accounting is in [data/README.md](data/README.md).

## Labels

Labels follow the GZ2 decision tree using debiased vote fractions and a fixed
confidence threshold `c = 0.5`:

1. Reject objects with fewer than 20 classifications or artifact vote ≥ 0.5.
2. **Irr**: odd vote ≥ `c` and irregular vote ≥ `c`.
3. **E**: smooth vote ≥ `c` and completely-round plus in-between vote ≥ `c`.
4. **Edge**: features/disk vote ≥ `c` and edge-on vote ≥ `c`.
5. **S**: features/disk vote ≥ `c`, not edge-on, and spiral-arms vote ≥ `c`.

Objects that satisfy none of these branches are discarded as uncertain. The
Irr source pool was sufficient, so no fallback class or three-class reduction
was needed.

## Pipeline

```mermaid
flowchart LR
    S["Stratified 70/15/15 split<br/>420 train / 90 validation / 90 test"]:::shared
    I["Grayscale JPEG"]:::image --> IF["LBP + GLCM + Hu moments<br/>+ brightness: 70 features"]:::image
    IF --> IM["SVC and Random Forest"]:::model
    R["Rest-frame spectrum<br/>3750–7500 Å, 1 Å grid"]:::spectrum --> SF["Continuum + Dn4000 + lines<br/>+ statistics: 20 features"]:::spectrum
    SF --> SM["SVC + Random Forest<br/>+ HistGradientBoosting"]:::model
    S --> IM
    S --> SM
    IM --> V["Select per track by<br/>validation F1-macro"]:::select
    SM --> V
    V --> T["Evaluate once on test<br/>compare per-object errors"]:::select
    classDef image fill:#e5d4ff,stroke:#7145a3,color:#222;
    classDef spectrum fill:#cce5ff,stroke:#286a9f,color:#222;
    classDef model fill:#fff0b3,stroke:#9a6a00,color:#222;
    classDef shared fill:#f1f3f5,stroke:#555,color:#222;
    classDef select fill:#d8f3dc,stroke:#287a45,color:#222;
```

For spectra, redshift is used only for
`lambda_rest = 10**loglam / (1 + z)`. Flux is median-normalized and linearly
interpolated onto the common grid; uncovered edges use the nearest finite flux.
The image track never uses RGB. The two matrices contain only `objid` and their
respective numeric features. All thresholds and window definitions are fixed in
[config/config.yaml](config/config.yaml).

## Held-out results

Models are fitted on 420 training objects and selected using only the 90-object
validation set. These results are for the untouched 90-object test set:

| Track | Selected model | Validation F1-macro | Test accuracy | Test F1-macro | Test F1-weighted |
| --- | --- | ---: | ---: | ---: | ---: |
| Image | Random Forest | 0.5012 | 0.4333 | 0.4298 | 0.4311 |
| Spectrum | HistGradientBoosting | 0.6846 | 0.6556 | 0.6502 | 0.6509 |

![Image and spectrum test metrics](reports/figures/track_comparison.png)

![Per-class F1 comparison](reports/figures/per_class_f1_heatmap.png)

### Confusion matrices

| Image: Random Forest | Spectrum: HistGradientBoosting |
| --- | --- |
| ![Image confusion matrix](reports/figures/image_random_forest_test_confusion.png) | ![Spectrum confusion matrix](reports/figures/spectrum_hist_gradient_boosting_test_confusion.png) |

The image track is weakest on S (F1 = 0.3404); its largest error groups are
S → Irr (7), Edge → S (6), and Irr → E (6). The spectrum track improves every
per-class F1 in this run, especially Edge (0.6977) and Irr (0.7843), but still
confuses E → S (6), S → Edge (4), and S → Irr (4). The tracks disagree on 56 of
90 test objects. Full candidate metrics and per-object predictions are under
`reports/metrics/`; the generated analysis is in
[reports/comparison.md](reports/comparison.md).

### Spectrum examples

![One rest-frame spectrum per morphology class](reports/figures/spectrum_examples.png)

### Prediction gallery

Each row is a true class. Green predictions are correct and red predictions are
errors; all objects come from the deterministic test demo selection.

![Test prediction gallery](reports/figures/prediction_gallery.png)

### Cross-track disagreements

These are the first three disagreements in persisted test order, not manually
chosen successes. Captions state which track, if either, recovered the label.

![Examples where the tracks disagree](reports/figures/disagreements.png)

## Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

The app offers at most three preloaded examples per class from the test set. It
loads `models/image.joblib` and `models/spectrum.joblib`, recomputes their
predictions from the saved feature matrices, and displays the JPEG, the
rest-frame spectrum, both predictions, and the true class. It has no arbitrary
object lookup or upload path. `src/make_demo.py` generates
`data/processed/demo_examples.json` and all three showcase figures.

## Reproducibility

Python ≥ 3.11 is supported. The committed pipelines were regenerated with
scikit-learn 1.9.1; when using a different scikit-learn version, rerun training
instead of relying on cross-version model unpickling.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Network-required data assembly; committed raw data can be reused instead.
python src/build_sample.py
python src/make_features_cv.py
python src/make_features_spectra.py
python src/train.py
python src/compare.py
python -m src.make_demo

pytest tests/
streamlit run app/streamlit_app.py
```

Fixed choices: `seed = 42`; four balanced classes with 150 objects each;
`0.005 < z < 0.2`; `snMedian >= 5`; at least 20 GZ2 classifications; artifact
vote `< 0.5`; label confidence `0.5`; DR16 spectra and images; Hart et al. 2016
GZ2 debiased labels. There is no hyperparameter optimization. SVC pipelines use
`StandardScaler`; SVC and Random Forest use `class_weight = 'balanced'`, with
other estimator settings at sklearn defaults. Demo selection uses the first
three test objects per class and the first three cross-track disagreements in
the saved test order (`config.demo`).

## Discussion

The spectrum track outperforms the image track by 0.2204 test F1-macro in this
run. That gap is plausible rather than mysterious: Dn4000 and continuum shape
trace stellar populations, while nebular emission lines trace ongoing star
formation and gas conditions, all of which correlate with morphology. However,
these baselines do not establish which features cause the improvement; no
feature ablation or significance test was performed. The test set contains only
90 galaxies, GZ2 labels are noisy, and a single split can make differences look
more stable than they are. The strong spectrum score should therefore be read
as an observational result on this sample, not proof that spectra universally
replace images for morphology.

## Data citation and acknowledgment

Please cite:

- Willett et al. (2013), *Galaxy Zoo 2: detailed morphological classifications
  for 304,122 galaxies from the Sloan Digital Sky Survey*, MNRAS 435, 2835,
  [doi:10.1093/mnras/stt1458](https://doi.org/10.1093/mnras/stt1458).
- Hart et al. (2016), *Galaxy Zoo: comparing the demographics of spiral arm
  number and a new method for correcting redshift bias*, MNRAS 461, 3663,
  [doi:10.1093/mnras/stw1588](https://doi.org/10.1093/mnras/stw1588).
- Ahumada et al. (2020), *The 16th Data Release of the Sloan Digital Sky
  Surveys*, ApJS 249, 3,
  [doi:10.3847/1538-4365/ab929e](https://doi.org/10.3847/1538-4365/ab929e).

For SDSS data, use the official
[citing-SDSS guidance](https://www.sdss.org/collaboration/citing-sdss/) and the
standard acknowledgment:

> Funding for the Sloan Digital Sky Survey IV has been provided by the Alfred P.
> Sloan Foundation, the U.S. Department of Energy Office of Science, and the
> Participating Institutions. SDSS-IV acknowledges support and resources from
> the Center for High Performance Computing at the University of Utah. The SDSS
> website is www.sdss.org.
>
> SDSS-IV is managed by the Astrophysical Research Consortium for the
> Participating Institutions of the SDSS Collaboration.

## Tags

`galaxy-morphology` · `galaxy-zoo` · `sdss-dr16` · `astronomy` ·
`machine-learning` · `computer-vision` · `spectroscopy` · `scikit-learn` ·
`streamlit` · `reproducible-research`
