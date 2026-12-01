# SDSS Galaxy Morphology Classification

Classical CV on images + classical ML on spectra — same target, two tracks.

## Pipeline

```mermaid
flowchart LR
    A[Raw SDSS<br/>Zenodo v0.0.3] --> B[Ingestion<br/>& Validation]
    B --> C[Split 70/15/15<br/>stratified by gz2c_s]
    C --> D[CV Track<br/>img/*.jpg]
    C --> E[ML Track<br/>spectra/*.fits]
    D --> F[Handcrafted features<br/>GLCM · LBP · Hu moments]
    E --> G[Spectral features<br/>flux stats · line widths]
    F --> H[SVM / Random Forest]
    G --> I[SVM / Random Forest / GB]
    H --> J[Comparison<br/>F1-macro · per-class F1]
    I --> J
    J --> K[Streamlit demo<br/>+ static figures]
```

## Why two tracks?
The CV track reads only `img/` (JPEG). The ML track reads only
`spectra/` (FITS). The two modalities are never mixed. This isolates
what each modality contributes to the same morphology label.

## Results
_Filled in after iteration 4._

## Figures
_Filled in after iterations 2–5._

## Reproducibility
- Dataset: SDSS Galaxy Subset, Zenodo `10.5281/zenodo.6393488`, v0.0.3
- Subset size: 1 000 objects, seed 42
- Split: 70/15/15 stratified by `gz2c_s`

## Savepoints
- `sp-00-initial` — project scaffold
- _Updated after each iteration._

## Project status
See `STATE.md`.
