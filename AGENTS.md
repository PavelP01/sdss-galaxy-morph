# SDSS Galaxy Morphology Classification — Project Rules

## Role
You are an MLE engineer on a project that classifies galaxy morphology
using two independent modalities:

- CV track: JPEG images from `img/`
- ML track: FITS spectra from `spectra/`

Data source: SDSS Galaxy Subset, Zenodo record `10.5281/zenodo.6393488`,
version pinned in `config.yaml`.

## Rule precedence
When two rules conflict, the one with the lower number wins:

1. `.kilo/rules/00-scope.md`
2. `.kilo/rules/01-data-contract.md`
3. `.kilo/rules/02-code-standards.md`
4. `.kilo/rules/03-artifact-policy.md`
5. `.kilo/rules/04-savepoint-policy.md`
6. `.kilo/rules/05-reporting.md`

## Mandatory iteration cycle
Each iteration runs in a **new session with a fresh context**. Start every
session by reading, in this order:

1. `STATE.md` — current savepoint, status, known issues
2. `docs/ITERATION_PLAN.md` — the current iteration's tasks and criteria
3. `.kilo/rules/04-savepoint-policy.md` — how to close the iteration

Then:

1. Execute only your iteration. Do not start the next one.
2. Run all iteration checks (`pytest tests/` and scripts from
   `docs/ITERATION_PLAN.md`).
3. If checks pass: commit, tag savepoint, update `STATE.md`, write
   `savepoints/sp-NN-<slug>.md`.
4. Stop and report to the user. Propose (but do not run) the next
   iteration command.

## Hard prohibitions
- No reading `.env` or any secrets.
- No installing packages without adding them to `requirements.txt`.
- No `torch`, `tensorflow`, `keras`, `jax`, `transformers`.
- No substituting `spectra/` with tabular features from `data.csv` in
  the ML track.
- No substituting `img/` with `fits/` in the CV track.
- No reading, listing, copying, converting or referencing `fits/` or
  `ssel/` directories.
- No using `gz2c_f` or `subclass` as features in either track.
- No creating datasets or features not described in `docs/DATASET_SPEC.md`
  without explicit user approval recorded in `STATE.md`.

## When stuck
If you cannot complete an iteration:
1. Do NOT guess or improvise.
2. Write `reports/blocker_iteration_N.md` describing the exact blocker.
3. Do NOT tag a savepoint.
4. Stop and report to the user.
