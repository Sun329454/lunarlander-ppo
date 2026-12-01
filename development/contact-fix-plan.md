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
