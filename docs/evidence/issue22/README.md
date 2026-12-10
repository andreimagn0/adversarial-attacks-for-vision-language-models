# Issue #22 evidence

Logs, manifests, diagnostics and result rows from the December 9 GPU runs.

- `2026-12-09/`: the ten-question development run reported in
  `docs/issue22_measurements_2026-12-09.md`. `frozen-source/` is the exact
  source tree that run executed, which no commit matches exactly.
- `final-integration-2026-12-09/`: one-example check of the reconciled source.
- `main-compatible-2026-12-09/`: the same check after merging current main.

PNG images are not committed, in line with the repo's rule that adversarial
PNGs stay local. Each image's SHA-256 is recorded in its generation manifest
or diagnostic JSON, so a rerun of the documented command can be verified
byte for byte.
