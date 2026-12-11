# Galaxy Morphology: Spectra versus Images

Can we tell a galaxy's shape from its spectrum alone? This project compares two
simple machine learning approaches on the same 600 galaxies:

- one model looks only at the galaxy image;
- the other looks only at its spectrum — how its light changes with wavelength.

The goal is not to build the most powerful classifier. It is to compare what
these two different views of a galaxy can tell us. Neither model receives the
other model's data, the galaxy's coordinates, or its labels from Galaxy Zoo.

The dataset is built by the code in this repository, not downloaded as a
ready-made machine learning dataset. The demo shows both correct predictions
and mistakes on galaxies that were not used for training or model selection.

## Data: three sources, one sample

| What we need | Source | What it provides |
| --- | --- | --- |
| Galaxy shapes | [Galaxy Zoo 2, Hart et al. 2016 table](https://gz2hart.s3.amazonaws.com/gz2_hart16.fits.gz) | Labels based on volunteer votes |
| Spectra | [SDSS DR16](https://www.sdss.org/dr16/) | Light measurements and redshifts |
| Images | [SDSS DR16 SkyServer](https://skyserver.sdss.org/dr16/) | 150 × 150 JPEG galaxy images |

```mermaid
flowchart LR
    A["Galaxy Zoo 2<br/>galaxy shape votes"]:::labels --> D["Find the same galaxies<br/>in GZ2 and SDSS"]:::join
    B["SDSS DR16<br/>spectra and sky positions"]:::spectra --> D
    D --> S["Apply quality cuts<br/>choose 150 galaxies per class"]:::sample
    C["SDSS SkyServer"]:::images --> W["Download images"]
    S --> W
    S --> P["Download spectra"]
    W --> F["600 galaxies with<br/>labels, images and spectra"]:::sample
    P --> F
    classDef labels fill:#fff0b3,stroke:#9a6a00,color:#222;
    classDef spectra fill:#cce5ff,stroke:#286a9f,color:#222;
    classDef images fill:#e5d4ff,stroke:#7145a3,color:#222;
    classDef join fill:#ffe0cc,stroke:#a64d1a,color:#222;
    classDef sample fill:#d8f3dc,stroke:#287a45,color:#222;
```

Galaxies are matched across the catalogs by their catalog object ID. When a
position match is needed, their sky positions must be closer than 1 arcsecond
(1/3600 of a degree). This prevents us from combining data from two different
galaxies.

I started with 2,400 candidates. After catalog matching and quality checks,
2,339 remained available for sampling. The final sample contains 600 galaxies,
with 150 in each class. All 600 spectra and images downloaded successfully.
Numbers for every stage are in [data/README.md](data/README.md).

## The four classes

The short labels used in tables and figures mean:

- **E — elliptical:** a smooth, round or oval galaxy without a clear disk.
- **S — spiral:** a disk galaxy with visible spiral arms.
- **Edge — edge-on spiral:** a disk galaxy seen from the side.
- **Irr — irregular:** a galaxy without a clear regular shape.

Galaxy Zoo volunteers answered a series of questions about each galaxy rather
than choosing these four labels directly. I convert their answers into labels
with a fixed 50% confidence rule:

1. Remove galaxies with fewer than 20 classifications or strong evidence that
   the object is an image artifact.
2. **Irr:** at least half of the votes support both “odd” and “irregular”.
3. **E:** at least half support “smooth”, and the roundness votes also pass the
   50% threshold.
4. **Edge:** at least half support “features or disk” and “edge-on”.
5. **S:** at least half support “features or disk” and “spiral arms”, but the
   galaxy is not classified as edge-on.

Galaxies that do not pass any branch are left out as uncertain. There were
enough irregular galaxies, so no class had to be removed or replaced.

## How the models work

```mermaid
flowchart LR
    S["Split the 600 galaxies<br/>420 train / 90 validation / 90 test"]:::shared
    I["Grayscale image"]:::image --> IF["Texture, shape and brightness<br/>70 image features"]:::image
    IF --> IM["SVC and Random Forest"]:::model
    R["Spectrum on a common<br/>wavelength grid"]:::spectrum --> SF["Spectrum shape, 4000 Å break,<br/>emission lines and statistics<br/>20 spectrum features"]:::spectrum
    SF --> SM["SVC, Random Forest and<br/>HistGradientBoosting"]:::model
    S --> IM
    S --> SM
    IM --> V["Choose one model per track<br/>using validation F1-macro"]:::select
    SM --> V
    V --> T["Final check on the 90<br/>unseen test galaxies"]:::select
    classDef image fill:#e5d4ff,stroke:#7145a3,color:#222;
    classDef spectrum fill:#cce5ff,stroke:#286a9f,color:#222;
    classDef model fill:#fff0b3,stroke:#9a6a00,color:#222;
    classDef shared fill:#f1f3f5,stroke:#555,color:#222;
    classDef select fill:#d8f3dc,stroke:#287a45,color:#222;
```

For images, the features describe texture, overall shape and brightness. Color
is not used.

For spectra, the main feature groups are:

- **Continuum shape:** the broad, smooth shape of the spectrum. It shows how
  the amount of light changes across wide wavelength ranges.
- **Dn4000, or the 4000 Å break:** a comparison of light just below and just
  above 4000 ångströms. It gives clues about the ages of the galaxy's stars.
- **Emission lines:** narrow peaks produced by gas. Their strength can indicate
  star formation and other activity in the galaxy.
- **Basic statistics:** values such as quantiles, variation and skewness that
  summarize the whole spectrum.

Redshift is used only to shift each spectrum to its rest frame, so the same
physical features line up at the same wavelengths. It is not a model input.
All feature definitions and thresholds are fixed in
[config/config.yaml](config/config.yaml).

### Why these particular models?

With only 420 training galaxies, large neural networks are not a natural first
choice. These three classical methods work well with small tables of numeric
features, train quickly, and learn class boundaries in different ways:

- **SVC with an RBF kernel** is a strong baseline for small datasets. The RBF
  kernel lets it learn curved, non-linear boundaries instead of only straight
  lines between classes. Feature scaling is required so that large-valued
  features do not dominate the distance calculations.
- **Random Forest** combines many decision trees and uses their votes. It can
  learn non-linear patterns and interactions between features, while combining
  trees makes it less sensitive to individual unusual objects than a single
  tree. It also does not need feature scaling.
- **HistGradientBoosting** builds trees step by step, with each new tree trying
  to correct errors made so far. It is a strong general-purpose method for
  tabular data and gives the spectrum track a third, different way to combine
  its 20 features.

Together, they compare a distance-based method with two different tree-based
methods. I keep their scikit-learn hyperparameters at fixed defaults instead of
searching for the best validation score. This makes the experiment simpler and
reduces the risk of overfitting the small validation set.

## Results on held-out galaxies

The training set is used to fit the models. The validation set is used to choose
one model for each input type. The test set is left untouched until the final
check, so its 90 galaxies are new to every selected model.

**Bold rows show the selected models.** F1-macro is the main selection score;
it gives equal weight to each class. Test results are included for every model
to make the comparison complete, but they were not used to choose the winners.

| Input | Model | Validation F1-macro | Test accuracy | Test F1-macro | Test F1-weighted |
| --- | --- | ---: | ---: | ---: | ---: |
| Image | SVC (RBF) | 0.4933 | 0.4000 | 0.4056 | 0.4075 |
| Image | **Random Forest — selected** | **0.5012** | **0.4333** | **0.4298** | **0.4311** |
| Spectrum | SVC (RBF) | 0.6602 | 0.6111 | 0.6110 | 0.6132 |
| Spectrum | Random Forest | 0.6825 | 0.6222 | 0.6137 | 0.6147 |
| Spectrum | **HistGradientBoosting — selected** | **0.6846** | **0.6556** | **0.6502** | **0.6509** |

![Image and spectrum test metrics](reports/figures/track_comparison.png)

![Per-class F1 comparison](reports/figures/per_class_f1_heatmap.png)

### Where the models make mistakes

In a confusion matrix, rows are the true classes and columns are the predicted
classes. Numbers on the diagonal are correct predictions.

| Image: Random Forest | Spectrum: HistGradientBoosting |
| --- | --- |
| ![Image confusion matrix](reports/figures/image_random_forest_test_confusion.png) | ![Spectrum confusion matrix](reports/figures/spectrum_hist_gradient_boosting_test_confusion.png) |

The image model has the most trouble with spirals: their F1 score is 0.3404.
Its largest error groups are S → Irr (7), Edge → S (6), and Irr → E (6). The
spectrum model scores higher for every class in this run, especially Edge
(0.6977) and Irr (0.7843). It still makes mistakes, mainly E → S (6), S → Edge
(4), and S → Irr (4). The two models disagree on 56 of the 90 test galaxies.

All metrics and individual predictions are in `reports/metrics/`. A generated
summary is available in [reports/comparison.md](reports/comparison.md).

### What the spectra look like

![One rest-frame spectrum per morphology class](reports/figures/spectrum_examples.png)

### Predictions on individual galaxies

Each row is one true class. Green predictions are correct; red predictions are
mistakes. The galaxies are selected by code from the test set, not picked by
hand to make the models look good.

![Test prediction gallery](reports/figures/prediction_gallery.png)

### When the two models disagree

These are the first three disagreements in the saved test order. The captions
show which model, if either, found the true class.

![Examples where the tracks disagree](reports/figures/disagreements.png)

## What these results tell us

The spectrum model clearly does better here: its test F1-macro is 0.6502,
compared with 0.4298 for the image model. This is not as surprising as it may
seem. A spectrum carries information about stars and gas. The 4000 Å break and
the broad spectrum shape are linked to stellar age, while emission lines can
point to star formation. These properties often relate to galaxy shape.

Still, this does **not** mean that spectra are always better than images. Only
90 galaxies are in the test set, the labels are not perfect, and another data
split could give a different gap. I also have not tested each feature on its
own, so I cannot say exactly which ones drive the result. The honest conclusion
is narrower: on this sample, the spectrum features work better, and the reasons
above make that result physically reasonable.

## Try the Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

The app contains three preloaded test examples per class. For each galaxy, it
shows the image, the rest-frame spectrum, both model predictions and the true
class. The selected models are loaded from `models/`. There is no upload option
or arbitrary object search, which keeps the demo focused on the held-out set.

`src/make_demo.py` creates `data/processed/demo_examples.json` and the three
showcase figures above.

## Reproduce the project

Python 3.11 or newer is required. The saved models were built with scikit-learn
1.9.1. If you use a different scikit-learn version, rerun the training step
rather than loading the saved models across versions.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# This download step needs network access. You can skip it when using
# the raw data already stored in this repository.
python src/build_sample.py
python src/make_features_cv.py
python src/make_features_spectra.py
python src/train.py
python src/compare.py
python -m src.make_demo

pytest tests/
streamlit run app/streamlit_app.py
```

Key settings:

- random seed `42`;
- 150 galaxies per class and a 70/15/15 train/validation/test split;
- redshift between 0.005 and 0.2, with spectrum `snMedian >= 5`;
- at least 20 Galaxy Zoo classifications and a 50% label confidence threshold;
- SDSS DR16 images and spectra, with Hart et al. 2016 debiased GZ2 votes;
- no hyperparameter search and no neural networks.

SVC pipelines include feature scaling. SVC and Random Forest use balanced class
weights; other model settings remain at their scikit-learn defaults. Demo
examples and disagreement panels are selected in saved test order, as defined
in `config.demo`.

## Tags

`galaxy-morphology` · `galaxy-zoo` · `sdss-dr16` · `astronomy` ·
`machine-learning` · `computer-vision` · `spectroscopy` · `scikit-learn` ·
`streamlit` · `reproducible-research`
