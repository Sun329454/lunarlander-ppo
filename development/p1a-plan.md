# P1-A failure diagnosis

User-approved scope: diagnose stable landings that fail the pad criterion,
low-altitude lateral/attitude control, contact/liftoff events and engine use.
Start from `p0-v1` on `analysis/p1a-failure-diagnosis`. No policy training,
reward changes, checkpoint reselection or use of reserved final-test seeds.

## Frozen diagnostic protocol

- Six existing best models: control/DR × training seeds 42/43/44.
- Paired developer episode seeds 90000–90049. Three scenarios: nominal,
  wind (15,1.5), pure wind 20 (turbulence 0). Total: 900 episodes.
- Use common.episode and a read-only on_step callback; do not change common.py.
- Read world coordinates and contact bits to separate off-center-only,
  centered-but-missing-contact, and both failures among stable non-pad outcomes.
- Record pad-relative position/clearance, contact state, pre-contact low-altitude
  motion, first contact, later liftoffs, engine duty and action switches.
- Low altitude: observation y in [0,0.3], strictly before first leg contact.
  Report coverage/counts; no speed threshold defines a newly invented success.
- Trace rows are POST-action observations. First-contact vx/vy/angle already in
  common.episode are PRE-contact observations. Distinguish these in the report.
- Per-episode compressed traces, model hashes, source snapshots, immutable output.
- Case selection: earliest (training seed, developer seed) satisfying each of
  DR pad improvement, DR pad regression, both stable non-pad in wind, and both
  stable non-pad in pure strong wind. Report absent categories honestly.
- Aggregate ratios describe this developer set, not independent final evidence.

## Implementation and checks

- [ ] Tests: exact outcome decomposition, telemetry leaves physics/actions/reward
  unchanged, low-altitude coverage, accounting, replay, output protection.
- [ ] Isolated diagnostic collector and reusable analysis CLI; no training edits.
- [ ] Run full suite; commit code/protocol before collecting the 900 episodes.
- [ ] Audit complete pairs, labels, counts, trace accounting and source hashes.
- [ ] Generate a readable report, failure tables and paired trajectory plots.
- [ ] Preserve all previous artifacts, review, commit results, deliver outputs.

## Evidence-driven measurement audit

The developer run found near-horizontal stable landers with false leg flags.
Read-only sample replays showed active Box2D ground contacts despite those flags.
Before interpreting these as policy failures, replay all 900 episodes with an
additional contact-edge observer, require unchanged original states/actions/
rewards, and record actual touching ground contacts and physical liftoffs.
This is a measurement audit, not a change to observations/rewards/success.
Preserve official pad_success and report any physical-contact criterion only as
a separately named shadow diagnostic. Do not infer actual bouncing from flag
transitions alone. Save the installed environment source and hash.
