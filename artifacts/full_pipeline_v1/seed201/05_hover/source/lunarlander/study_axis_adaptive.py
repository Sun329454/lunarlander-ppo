"""Locked axis ablation with paired testing and post-contact diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from .axis_adaptive import AxisCompensator, AxisConfig
from .contact_env import FRICTION_ENV_ID
from .friction_diagnostics import contact_sample
from .landing import landing_state
from .paths import ROOT
from .provenance import record_provenance
from .study_adaptive import FRESH, PRIOR, dependency_hashes, model_path
from .study_probe import GRID, SEEDS, Probe, actor, components, load, sha

BASE = ROOT/'artifacts/adaptive_v1'
VALIDATION = 610000
HISTORICAL_TEST = 620000
FRESH_TEST = 630000


def candidates():
    return [dict(name=name, config=AxisConfig(alpha, gain).to_dict()) for name, alpha, gain in (
        ('reference', .1, 1.), ('force_only', .1, 0.), ('half_torque', .1, .5),
        ('double_torque', .1, 2.), ('fast_torque', .25, 1.), ('fast_half_torque', .25, .5))]


def run(job):
    cohort, model_seed, spec, base_config, start, count, grids = job
    torch.set_num_threads(1)
    policy = actor(load(model_path(cohort, model_seed)))
    calibration = dict(np.load(PRIOR/'estimator.npz'))
    args = components(model_seed) if cohort == 'historical' else None
    rows = []
    for wind, turb in grids:
        env = (Probe('D0', *args, grid=(wind,turb), telemetry=True) if args else
               gym.make(FRICTION_ENV_ID, continuous=False, enable_wind=bool(wind or turb),
                        wind_power=wind, turbulence_power=turb))
        for seed in range(start, start+count):
            obs, _ = env.reset(seed=seed)
            ctrl = AxisCompensator(calibration, base_config, AxisConfig(**spec['config']))
            contacted = False
            first_pad = first_step = theta = omega = vx = vy = None
            fuel = changed = active_steps = post_air = liftoffs = 0
            airborne_run = longest_air = 0
            error_sum = error_count = 0
            for step in range(1, 1001):
                active = env.phase == 2 if args else obs[1] <= .45
                nominal = policy(obs) if active or not args else 0
                action = ctrl.command(obs, policy) if active and not contacted else nominal
                changed += int(action != nominal)
                active_steps += int(active and not contacted)
                nxt, _, term, trunc, _ = env.step(action)
                fuel = env.combo_fuel if args else fuel + .3*(action == 2) + .03*(action in (1,3))
                contact = bool(any(nxt[6:8]))
                if not contacted and contact:
                    points = contact_sample(env.unwrapped)['points']
                    raw = env.unwrapped
                    first_pad = int(bool(points) and all(raw.helipad_x1 <= p[0] <= raw.helipad_x2 for p in points))
                    first_step = step
                    theta, omega, vx, vy = map(float, (abs(obs[4]), abs(obs[5]), abs(obs[2]), obs[3]))
                # Diagnostic only: never fed to the controller or the policy.
                if contacted and not contact:
                    liftoffs += int(bool(any(obs[6:8])))
                    post_air += 1
                    airborne_run += 1
                    longest_air = max(longest_air, airborne_run)
                else:
                    airborne_run = 0
                if active and not contacted:
                    error_sum += abs(float(obs[0])); error_count += 1
                    ctrl.update(obs, action, nxt, terminated=term, truncated=trunc)
                contacted |= contact
                obs = nxt
                if term or trunc:
                    break
            state = landing_state(env.unwrapped, obs, term, trunc)
            rows.append(dict(cohort=cohort, model=model_seed, arm=spec['name'], seed=seed,
                wind=wind, turb=turb, success=state['physical_pad_success'], timeout=int(trunc and not term),
                crashed=state['crashed'], out_of_bounds=state['out_of_bounds'],
                stable_center_outside=state['stable_center_outside'],
                first_pad=first_pad, first_step=first_step, precontact_theta=theta,
                precontact_omega=omega, precontact_vx=vx, precontact_vy=vy,
                fuel=fuel, steps=step, changed=changed, active_steps=active_steps,
                mean_abs_x=error_sum/error_count if error_count else None,
                liftoffs=liftoffs, postcontact_air_steps=post_air, longest_postcontact_air_steps=longest_air))
        env.close()
    return rows


def collect(jobs, workers):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        pending = [pool.submit(run, job) for job in jobs]
        for i, future in enumerate(as_completed(pending), 1):
            rows.extend(future.result())
            print(f'Completed {i}/{len(jobs)} jobs; {len(rows)} episodes', flush=True)
    df = pd.DataFrame(rows).sort_values(['cohort','model','arm','wind','turb','seed'])
    if df.duplicated(['cohort','model','arm','wind','turb','seed']).any():
        raise ValueError('Duplicate episodes')
    return df


def verify(out):
    protocol = json.loads((out/'protocol.json').read_text())
    for path, digest in protocol['dependencies'].items():
        if sha(ROOT/path) != digest:
            raise ValueError(f'Changed dependency: {path}')
    provenance = json.loads((out/'provenance.json').read_text())
    for path, digest in provenance['source_sha256'].items():
        if sha(out/'source'/path) != digest or sha(ROOT/path) != digest:
            raise ValueError(f'Changed source since locking: {path}; use a new study')
    return protocol


def validate(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    base = json.loads((BASE/'selected.json').read_text())['selected']['config']
    if base['alpha'] != .1:
        raise ValueError('This study requires the locked adaptive-v1 alpha=.1 reference')
    fresh_seeds = [s for s, _ in json.loads((FRESH/'frozen.json').read_text())]
    deps = dependency_hashes()
    for p in [BASE/'selected.json', BASE/'episodes.csv', BASE/'fresh_episodes.csv',
              FRESH/'frozen.json', *[model_path('fresh', s) for s in fresh_seeds]]:
        deps[p.relative_to(ROOT).as_posix()] = sha(p)
    protocol = dict(version='axis-adaptive-v1', base_config=base, candidates=candidates(),
        historical_seeds=list(SEEDS), fresh_seeds=fresh_seeds, grid=GRID,
        validation=[VALIDATION, VALIDATION+19], historical_test=[HISTORICAL_TEST,HISTORICAL_TEST+99],
        fresh_test=[FRESH_TEST,FRESH_TEST+99], dependencies=deps,
        hypothesis='Separate torque smoothing and gain; preserve force compensation, contact lockout and frozen PPO.',
        selection='Historical validation only: nominal/20-2 loss <=3pp; timeout rise <=3pp. Highest equal-grid success; listed order breaks ties. Reference can win.',
        acceptance='For BOTH cohorts: >=1pp over reference, paired cluster bootstrap lower bound >0, majority of model seeds improve; nominal/20-2 loss <=3pp, timeout rise <=3pp.',
        diagnostics='First-touch/impact metrics and postcontact airborne duration are descriptive, not proof of causation. No contact reactivation in this experiment.',
        demo=dict(model=42, seed=HISTORICAL_TEST, grid=[20,2], selection='fixed before test; never filter by outcome'))
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    record_provenance(out, sources=[ROOT/'lunarlander'/p for p in (
        'axis_adaptive.py','study_axis_adaptive.py','adaptive.py','study_adaptive.py',
        'study_probe.py','study_hover_factorial.py','contact_env.py','landing.py','rewards.py',
        'descent.py','wind_focus.py','hover.py','friction_diagnostics.py','provenance.py')])
    df = collect([('historical', s, spec, base, VALIDATION, 20, GRID)
                  for spec, s in product(candidates(), SEEDS)], workers)
    df.to_csv(out/'validation.csv', index=False)
    score = df.groupby('arm').agg(success=('success','mean'), timeout=('timeout','mean'))
    nominal = df.query('wind==0 and turb==0').groupby('arm').success.mean()
    strong = df.query('wind==20 and turb==2').groupby('arm').success.mean()
    eligible = [spec for spec in candidates() if nominal[spec['name']] >= nominal.reference-.03000001
                and strong[spec['name']] >= strong.reference-.03000001
                and score.loc[spec['name'],'timeout'] <= score.loc['reference','timeout']+.03000001]
    selected = max(eligible, key=lambda s: score.loc[s['name'],'success'])
    (out/'selected.json').write_text(json.dumps(dict(selected=selected,
        eligible=[s['name'] for s in eligible], protocol_sha=sha(out/'protocol.json'),
        validation_sha=sha(out/'validation.csv')), indent=2), encoding='utf-8')
    print(score.to_string(), flush=True)
    print('SELECTED', selected, flush=True)


def evaluate(out, workers, fresh=False):
    protocol = verify(out)
    lock = json.loads((out/'selected.json').read_text())
    if sha(out/'protocol.json') != lock['protocol_sha'] or sha(out/'validation.csv') != lock['validation_sha']:
        raise ValueError('Protocol or validation changed after selection')
    file = out/('fresh_episodes.csv' if fresh else 'episodes.csv')
    if file.exists():
        raise FileExistsError(file)
    cohort = 'fresh' if fresh else 'historical'
    seeds = protocol['fresh_seeds'] if fresh else protocol['historical_seeds']
    start, end = protocol['fresh_test'] if fresh else protocol['historical_test']
    specs = [protocol['candidates'][0], {**lock['selected'],'name':'candidate'}]
    df = collect([(cohort, s, spec, protocol['base_config'], start, end-start+1, protocol['grid'])
                  for spec,s in product(specs,seeds)], workers)
    df.to_csv(file,index=False)
    print(df.groupby('arm').success.mean().to_string(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('validate','test','fresh'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    a = p.parse_args()
    if a.workers < 1:
        p.error('workers must be positive')
    if a.phase == 'validate':
        validate(a.output,a.workers)
    else:
        evaluate(a.output,a.workers,a.phase=='fresh')


if __name__ == '__main__':
    main()
