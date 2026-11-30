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

- [x] Tests: exact outcome decomposition, telemetry leaves physics/actions/reward
  unchanged, low-altitude coverage, accounting, replay, output protection.
- [x] Isolated diagnostic collector and reusable analysis CLI; no training edits.
- [x] Run full suite; commit code/protocol before collecting the 900 episodes.
- [x] Audit complete pairs, labels, counts, trace accounting and source hashes.
- [x] Generate a readable report, failure tables and paired trajectory plots.
- [x] Preserve all previous artifacts, review, commit results, deliver outputs.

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

## Verification and findings

- 28 local tests passed. Diagnostic collector executed from clean commit
  `a461987`; contact replay records its later code/source snapshot separately.
- Completed 900 original diagnostic episodes and 900 identical-trajectory
  contact replays; 450 control/DR pairs, 1,800 compressed trace files.
- All 900 first contact times match between flags and physical contact edges.
- All 157 centered, stable episodes with incomplete final contact flags still
  have both legs physically touching the ground. Keep original metrics and
  report shadow sensitivity separately; do not claim an environment fix.
- Independent review found no blocking collector issues. Contact denominator
  and source/label audit suggestions were implemented. Review explicitly
  cautioned against causal interpretation of outcome-conditioned metrics and
  against treating shadow counts as results of fixing contact flags.
- `scripts.verify_p1a` recomputed trace lengths, rewards, costs, labels,
  contact transitions, hashes, source snapshots and denominator counts.
- 486 historical artifact hashes passed. No changes to common.py, train.py,
  randomization.py or pre-existing models/results.
- Full report: `artifacts/p1a_analysis_v2/report.md`. Main and supplemental
  data are preserved in their own versioned directories. No new training.
