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

- [ ] Add regression coverage for evaluation preflight (invalid/empty protocol,
  path traversal, duplicate inputs), source provenance, actual final validation,
  and analysis that never writes into input evidence.
- [ ] Harden evaluation preflight and record Git commit, dirty state, package
  versions, source hashes and an exact source snapshot in each new evaluation.
- [ ] Require a new analysis output directory for both analysis entry points.
  Support explicit original-analysis inputs, derive counts from supplied data,
  and keep plots/statistics/manifests together in the new directory.
- [ ] Document branch/tag/commit conventions and immutable experiment artifacts.
- [ ] Run the full suite, a tiny real PPO training/validation run, a small real
  saved-model evaluation, original/wind analysis checks and artifact hash checks.
  Commit verified code locally and deliver a reviewable patch/bundle. No push or
  merge is needed to complete this local implementation.

## Review focus

Existing directories must remain untouched, including failed preflight; invalid
protocols must not leave apparently valid evaluations; single or unequal episode
counts must be described accurately; final callback evidence must match the last
optimizer update; existing committed artifacts must remain byte-for-byte intact.

## Validation log

Results will be recorded after running checks, with local CPU validation clearly
distinguished from reproducing full training or historical Windows results.
