# P1-B: stratified domain randomization

Authorized next optimization after P1-A. Preserve the environment, PPO,
reward, original data and checkpoints. New branch: experiment/stratified-dr-v1.

## Frozen comparison

- A/uniform: existing DR, 25% nominal and 75% joint continuous wind/turbulence.
- B/stratified: 25% each nominal, pure wind, pure turbulence, joint disturbance.
- Same wind [0,20], turbulence [0,2], original observations/reward/physics.
- Seeds 42/43/44; each paired run starts from the same original final model
  plus optimizer state. Each adds 1,048,576 steps (6,291,456 steps total).
- No edits to original common.py, train.py or randomization.py. Focused modules
  use existing PPO and post-update callback lifecycle.

## Measurement version 2 (read-only)

Primary physical_pad_success = natural stable landing + center within platform
+ actual touching Box2D ground contacts for both legs. Preserve legacy
pad_success alongside it; do not rewrite historical results or compare unlike
metric values. Flags remain in policy input, reward and wind gating unchanged.

Validation: seeds12000–12049, nominal/wind/pure wind20, every65536 post-update
steps including final update. Select by a frozen tuple: if nominal physical
pad rate >=90%, maximize mean physical pad rate of the two wind scenarios,
then nominal rate, then original return. Otherwise prioritize nominal rate,
then wind rate, then original return. First checkpoint wins exact ties.

Final test: previously reserved60000–60099, all11 historical disturbance
scenarios, six selected models plus heuristic =7700 episodes. Freeze selected
model hashes before evaluation, never tune or reselect after viewing test.
Primary: physical pad rate in wind(15,1.5). Secondary: purewind20, nominal,
legacy metrics, crashes, stable-outside-center, fuel proxy and episode length.
Report per-training-seed results, seed SD and paired two-way bootstrap.

Engineering retention target (not guaranteed): >=5pp primary improvement,
nominal loss <=3pp, positive primary change in >=2/3 paired training seeds.
Intervals and n_train=3 limit general claims even if these targets pass.

## Tasks

- [x] RED→GREEN tests for read-only physical metrics, stratified mixture and
  deterministic replay, selection ordering and immutable experiment outputs.
- [x] Implement isolated measurement/training/evaluation/analysis entry points.
- [x] Review and run full tests; commit code and protocol before training.
- [x] Complete six training runs; audit same start/budget/selection and actual
  sampled environment categories. Freeze best hashes, then final evaluation.
- [x] Complete paired analysis and report all benefits/costs or failure to
  improve. Preserve old artifacts and package code/history/evidence.

## Execution evidence and decision

- Training source frozen at13c7680; smoke pipeline passed using developer seeds.
- Six real CPU training runs completed, total added steps6,291,456; each paired
  initialization, optimizer continuation, budget and validation ordering passed.
- Final evaluation completed7700 episodes on60000–60099, with model hashes locked
  before testing; all16 post-update validations per run include final update.
- Final suite33/33 passed. Independent review found summary.csv should not be
  trusted for audited plots; regression reproduced and analysis now recomputes
  every aggregate from validated episodes. No training change was needed.
- Physical-contact primary wind pad rate: uniform58%, stratified51%; paired
  delta−7pp, bootstrap95%CI[−18,+4]pp, positive in1/3 training pairs.
- Nominal physical pad rates both100%; candidate failed the frozen engineering
  target and is not promoted. Engine command cost fell, but crashes rose.
- Legacy wind pad rates28.3%→31.7% reverse the physical-metric ordering; preserve
  both definitions and avoid declaring an optimization on the legacy rate alone.
- All486 historical artifact hashes passed; old models/data/core modules intact.
- Final report: artifacts/p1b_analysis_v1/report.md. Used final seeds are no
  longer unseen. No retuning or checkpoint reselection after final evaluation.
