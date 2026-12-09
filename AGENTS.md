# Project rules

This file is read automatically by every new Kimi Code session (and
sub-agent). Keep it short; the single source of truth is the spec.

## Working rules

1. `GALAXY_MORPH_spec_v3.0.txt` is the source of truth. Read it first,
   plus `config/config.yaml`, `data/README.md`, and `git log` before
   starting any work.
2. Any decision made in conversation (thresholds, endpoints, parameter
   values, design choices) MUST be written into the spec, config, or the
   relevant README immediately, in the same commit as the code it
   affects. Conversation-only decisions do not exist.
3. Every step ends with: artifacts on disk, `pytest tests/` green,
   an English commit message, and a version tag (see spec section 11).
4. All project artifacts (code, comments, commit messages, reports,
   READMEs) are in English; the spec file itself is in Russian.
5. No neural-network libraries (torch, tensorflow, keras, jax,
   transformers) — closed whitelist in spec section 4. No ready-made
   datasets: the sample is built by `src/build_sample.py` only.
