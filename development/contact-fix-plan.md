# Contact consistency repair — 2026-12-01

User requested correction of flag/physics inconsistency. Implement a versioned
environment, not a post-hoc observation patch: callbacks must maintain contact
state before Gymnasium builds observations, computes shaping and applies the
next step's wind. Retain lander collision handling, engine and termination code.

- New contact-v1 / LunarLanderContact-v1 subclass, active ground-contact sets per
  leg; identity keys per Box2D contact, idempotent begin/end, reset on new world.
- Install listener before reset's first physics step through subclass step hook.
- Existing LunarLander-v3 remains untouched. Library factory defaults stay
  legacy for historical scripts; normal train/evaluate/demo/compare CLI defaults
  corrected. Old protocols without an environment version resolve to legacy.
- Pin original experiment runner and historical replay selection to legacy;
  new wind study explicitly saves/passes its chosen environment version.
- Record environment version in results/configs; retain read-only physical
  metrics to assert corrected flags and physical pad outcomes agree.
- Tests: simultaneous contacts, duplicate callbacks, collision preservation,
  reset, actual Box2D flags, observation/reward/wind gating, deterministic replay,
  raw Gymnasium non-patching, protocol compatibility and end-to-end CLI smoke.
- Run a developer-seed frozen-model audit of both environments, preserving
  history and reserving future final seeds. This is compatibility/correctness
  validation, not evidence of retrained performance or policy improvement.
- Package local branch/tag and report. Do not modify installed dependencies,
  old weights/results or push/merge automatically.

## Completed evidence

- Core fix committed at a3550b8 before developer audit; source snapshot clean.
- 40 tests passed. Independent review found no blocking lifecycle/routing issue.
- 900 corrected episodes /277,224 frames: zero flag/contact mismatch,
  zero active-set/native-count mismatch and zero pad-criterion disagreement.
- 900 legacy episodes exactly replay P1-A;38,873 legacy mismatch frames and157
  legacy pad disagreements retained as evidence.
- 32,768-step corrected training smoke,12 evaluation episodes, legacy-protocol
  evaluation and corrected video recording completed.
- All1,800 trace hashes/source snapshots checked;486 historical artifact hashes
  and archived original wind-study verification passed.
- No production weights retrained or promoted; installed Gymnasium unchanged.
- Full report: artifacts/contact_fix_v1/report.md.
