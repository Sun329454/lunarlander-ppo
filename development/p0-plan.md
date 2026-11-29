# P0 evaluation hardening — 2026-11-29

## Scope and baseline

User-authorized P0: protect existing evidence, explicitly choose models, include
the final optimizer update in validation, derive chart counts from data, and
explain version management. Baseline: `7f2fa77`, tagged locally as
`baseline/pre-p0-20261129`; branch: `fix/p0-evaluation`.

The latest upstream already implements explicit evaluation selection, exclusive
output creation and post-update/final validation. Preserve these and test them;
do not repeat the completed wind experiment or change PPO/selection rules.

## Implementation plan

- [x] Add regression coverage for evaluation preflight (invalid/empty protocol,
  path traversal, duplicate inputs), source provenance, actual final validation,
  and analysis that never writes into input evidence.
- [x] Harden evaluation preflight and record Git commit, dirty state, package
  versions, source hashes and an exact source snapshot in each new evaluation.
- [x] Require a new analysis output directory for both analysis entry points.
  Support explicit original-analysis inputs, derive counts from supplied data,
  and keep plots/statistics/manifests together in the new directory.
- [x] Document branch/tag/commit conventions and immutable experiment artifacts.
- [x] Run the full suite, a tiny real PPO training/validation run, a small real
  saved-model evaluation, original/wind analysis checks and artifact hash checks.
  Commit verified code locally and deliver a reviewable patch/bundle. No push or
  merge is needed to complete this local implementation.

## Review focus

Existing directories must remain untouched, including failed preflight; invalid
protocols must not leave apparently valid evaluations; single or unequal episode
counts must be described accurately; final callback evidence must match the last
optimizer update; existing committed artifacts must remain byte-for-byte intact.

## Validation log

- macOS CPU / Python 3.11.15; all pinned requirements installed unchanged.
- `python -m unittest discover -s tests -v`: 20 tests passed.
- Regression tests observed RED before implementation; review found fractional
  protocol counts and unrelated-policy seed contamination, both reproduced and
  fixed with RED→GREEN tests.
- A real 32,768-step PPO smoke run validated at updates 4 and 8; loading final
  weights reproduced the last validation mean within 1e-8.
- Real evaluation: two policies × two scenarios × two development seeds = 8
  episodes. Both analysis entry points completed into new directories.
- Wind paired statistics agree with historical records within 1e-12; this is
  re-analysis of existing CSV, not reproduction of six full training runs.
- `python -m scripts.check_integrity --artifacts-only`: 486 files verified.
- `git diff --exit-code baseline/pre-p0-20261129 -- artifacts`: unchanged.
- `git diff --check` and compileall passed.
- Independent code review completed; both reported correctness findings fixed.
- Historical validation logic was already corrected upstream and is unchanged.
- Plot generation works; local fonts are not the Windows delivery fonts, so
  layout/font warnings do not establish visual parity with historical figures.
