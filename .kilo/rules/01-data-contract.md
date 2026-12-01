# 01 — Data contract

## Hard invariants
- All modalities are joined by `objid` (string).
- `data.csv` MUST contain columns: `objid`, `gz2c_s`, `redshift`,
  `stellarmass`, `modelMag_u`, `modelMag_g`, `modelMag_r`,
  `modelMag_i`, `modelMag_z`.
- `img/<objid>.jpg` MUST exist for every object in the subset.
- `spectra/<objid>.<ext>` MUST exist for every object in the subset.

## Target and prohibited columns
- The ONLY target variable is `gz2c_s`.
- `gz2c_f` MUST NOT be used as a feature in either track.
- `gz2c_f` MAY be used ONLY for post-hoc error analysis in iteration 4.
- `subclass` MUST NOT be used as a feature (spectroscopic leakage into CV).

## Verification
- `tests/test_data_contract.py` runs these checks.
- In iteration 1, if `spectra/` files are NOT FITS, follow the hybrid
  protocol in `docs/DATASET_SPEC.md` section 4.A.1:
    - unambiguous non-FITS (CSV with wavelength/flux, NPZ with wave/flux)
      → convert to FITS, record the rule in the savepoint;
    - ambiguous format → stop, write `reports/blocker_iteration_1.md`,
      do not tag, wait for user.

## Missing values
- `gz2c_s` empty → object MUST be dropped from the subset.
- `stellarmass` empty → kept; ML track uses tabular features only as
  optional add-ons.
- Any drop MUST be recorded in `STATE.md` with the count.

## Excluded directories (hard prohibition)
- `fits/` and `ssel/` are NOT part of the data contract.
- Reading from either directory is a contract violation.
- Any agent that opens, lists, copies, or references these directories
  MUST stop immediately, write `reports/blocker_<iteration>.md`, and
  report to the user.
