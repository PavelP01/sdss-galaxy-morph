# Project State

## Current savepoint
`sp-00-initial` — project scaffold only.

## Iteration progress

| Iter | Name | Savepoint | Status |
| :--- | :--- | :--- | :--- |
| 0 | Setup | sp-00-initial | done |
| 1 | Data ingestion & validation | sp-01-data-validated | pending |
| 2 | CV baseline | sp-02-cv-baseline | pending |
| 3 | ML baseline | sp-03-ml-baseline | pending |
| 4 | Comparison | sp-04-comparison | pending |
| 5 | Delivery | sp-05-delivery | pending |

## Known issues
- Spectrum file format in `spectra/` is not verified. Iteration 1 must
  verify on 5 samples before proceeding.
- `fits/` and `ssel/` directories are intentionally ignored. Do not use.

## Notes
- Dataset: SDSS Galaxy Subset v0.0.3, subset size 1 000 objects, seed 42.
- Target: `gz2c_s` (23 classes).
- Start each iteration in a NEW session, reading this file first.
