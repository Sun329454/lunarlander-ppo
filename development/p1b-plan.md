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

- [ ] RED→GREEN tests for read-only physical metrics, stratified mixture and
  deterministic replay, selection ordering and immutable experiment outputs.
- [ ] Implement isolated measurement/training/evaluation/analysis entry points.
- [ ] Review and run full tests; commit code and protocol before training.
- [ ] Complete six training runs; audit same start/budget/selection and actual
  sampled environment categories. Freeze best hashes, then final evaluation.
- [ ] Complete paired analysis and report all benefits/costs or failure to
  improve. Preserve old artifacts and package code/history/evidence.
