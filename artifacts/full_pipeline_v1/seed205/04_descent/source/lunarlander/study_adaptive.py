"""Validation, locked paired testing and independent-cohort replication."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from .adaptive import CompensationConfig, ConstantCompensator, OnlineCompensator
from .contact_env import FRICTION_ENV_ID
from .friction_diagnostics import contact_sample
from .landing import landing_state
from .paths import ROOT
from .provenance import record_provenance
from .study_probe import GRID, SEEDS, Probe, actor, components, load, sha

PRIOR = ROOT / 'artifacts/active_probe_v1'
FRESH = ROOT / 'artifacts/fresh_ppo_v1'
VALIDATION_START = 550000
TEST_START = 560000
FRESH_TEST_START = 600000


def candidates():
    return [dict(name='constant', kind='constant', config={'gain': 1.})] + [
        dict(name=f'ema-a{alpha:g}-g{gain:g}-t{track:g}', kind='ema',
             config=CompensationConfig(gain=gain, alpha=alpha, tracking_gain=track).to_dict())
        for alpha, gain, track in product((.10, .25), (.5, 1., 2.), (0., .25))]


def controller(spec, calibration):
    if spec['kind'] == 'constant':
        return ConstantCompensator(calibration, **spec['config'])
    if spec['kind'] == 'ema':
        return OnlineCompensator(calibration, CompensationConfig(**spec['config']))
    if spec['kind'] == 'none':
        return None
    raise ValueError(f"Unknown compensator {spec['kind']}")


def model_path(cohort, seed, fresh_root=FRESH):
    return PRIOR/f'D0_{seed}.zip' if cohort == 'historical' else Path(fresh_root)/f'seed{seed}/best_model.zip'


def run(job):
    cohort, seed, spec, start, count, grids, *fresh_paths = job
    fresh_root = Path(fresh_paths[0]) if fresh_paths else FRESH
    torch.set_num_threads(1)
    policy = actor(load(model_path(cohort, seed, fresh_root)))
    calibration = dict(np.load(PRIOR/'estimator.npz'))
    args = components(seed) if cohort == 'historical' else None
    rows = []
    for grid in grids:
        env = (Probe('D0', *args, grid=grid, telemetry=True) if args else
               gym.make(FRICTION_ENV_ID, continuous=False, enable_wind=bool(any(grid)),
                        wind_power=grid[0], turbulence_power=grid[1]))
        for ep in range(start, start+count):
            obs, _ = env.reset(seed=ep)
            ctrl = controller(spec, calibration)
            contacted = False
            changed = fuel = steps = airborne_steps = 0
            first_pad = None
            precontact_theta = precontact_omega = precontact_vx = None
            error_sum = 0.
            error_count = 0
            for steps in range(1, 1001):
                active = (env.phase == 2 if args else obs[1] <= .45)
                nominal = policy(obs) if active or not args else 0
                action = ctrl.command(obs, policy) if ctrl and active and not contacted else nominal
                changed += int(action != nominal)
                airborne_steps += int(active and not contacted)
                nxt, reward, term, trunc, info = env.step(action)
                # Probe overrides the prefix/window actions; its fuel is authoritative.
                if args:
                    fuel = env.combo_fuel
                else:
                    fuel += .3*(action == 2) + .03*(action in (1, 3))
                contact = bool(any(nxt[6:8]))
                if not contacted and contact:
                    points = contact_sample(env.unwrapped)['points']
                    raw = env.unwrapped
                    first_pad = int(bool(points) and all(raw.helipad_x1 <= p[0] <= raw.helipad_x2 for p in points))
                    precontact_theta, precontact_omega, precontact_vx = map(float, (abs(obs[4]), abs(obs[5]), abs(obs[2])))
                if not contacted and active:
                    error_sum += float(abs(obs[0]))
                    error_count += 1
                    if ctrl:
                        ctrl.update(obs, action, nxt, terminated=term, truncated=trunc)
                contacted |= contact
                obs = nxt
                if term or trunc:
                    break
            state = landing_state(env.unwrapped, obs, term, trunc)
            rows.append(dict(cohort=cohort, model=seed, arm=spec['name'], seed=ep,
                             wind=grid[0], turb=grid[1], success=int(state['physical_pad_success']),
                             timeout=int(trunc), fuel=fuel, first_pad=first_pad, steps=steps,
                             changed=changed, active_steps=airborne_steps,
                             mean_abs_x=error_sum/error_count if error_count else None,
                             precontact_theta=precontact_theta, precontact_omega=precontact_omega,
                             precontact_vx=precontact_vx))
        env.close()
    return rows


def collect(jobs, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for batch in pool.map(run, jobs) for row in batch]
    df = pd.DataFrame(rows)
    if df.duplicated(['cohort', 'model', 'arm', 'seed', 'wind', 'turb']).any():
        raise ValueError('Duplicate evaluation episodes')
    return df


def dependency_hashes():
    paths = [PRIOR/'estimator.npz']
    for seed in SEEDS:
        paths += [PRIOR/f'D0_{seed}.zip', PRIOR/f'window_{seed}.zip',
                  ROOT/f'artifacts/hover_timing_v1/uniform_{seed}/best_model.zip']
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def verify(out, *, require_current=False):
    protocol = json.loads((out/'protocol.json').read_text())
    for path, digest in protocol['dependencies'].items():
        if sha(ROOT/path) != digest:
            raise ValueError(f'Changed dependency: {path}')
    provenance = json.loads((out/'provenance.json').read_text())
    for path, digest in provenance['source_sha256'].items():
        if sha(out/'source'/path) != digest:
            raise ValueError(f'Executed source snapshot changed: {path}')
        if require_current and sha(ROOT/path) != digest:
            raise ValueError(f'Code changed since validation; choose a new study: {path}')
    return protocol


def validate(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(version='adaptive-v1', source='24138e7', training_seeds=list(SEEDS),
                    grid=GRID, validation=[VALIDATION_START, VALIDATION_START+19],
                    test=[TEST_START, TEST_START+99], fresh_test=[FRESH_TEST_START, FRESH_TEST_START+99],
                    candidates=candidates(), dependencies=dependency_hashes(),
                    selection='nominal and strong loss <=3pp, timeout rise <=3pp; highest equal-grid success; listed order breaks ties',
                    primary='selected vs D0 on new same-seed grid; >=3pp, >=2/3 models positive, nominal and 20/2 loss <=3pp, timeout rise <=3pp',
                    fresh='same fixed selected settings on five random-initialized goal-v1 PPO seeds; >=3pp and >=3/5 positive with the same guardrails',
                    limits='historical D0 has 15 inputs and prefix/window policies; fresh has 8 inputs. Report cohorts separately. No PPO updates in compensation comparisons.')
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    (out/'demo_plan.json').write_text(json.dumps(dict(
        selection='fixed before final testing; no outcome filtering', historical_model=42,
        fresh_model=101, episode_seed=TEST_START, scenes=[[0,0],[15,1.5],[20,2]],
        fresh_scenes=[[20,2]]), indent=2), encoding='utf-8')
    record_provenance(out, sources=[ROOT/'lunarlander'/p for p in
        ('adaptive.py', 'study_adaptive.py', 'study_probe.py', 'study_hover_factorial.py',
         'contact_env.py', 'landing.py', 'rewards.py', 'descent.py', 'wind_focus.py',
         'hover.py', 'friction_diagnostics.py')])
    specs = [dict(name='D0', kind='none', config={})] + candidates()
    df = collect([('historical', s, spec, VALIDATION_START, 20, GRID)
                  for spec, s in product(specs, SEEDS)], workers)
    assert len(df) == len(specs)*len(SEEDS)*len(GRID)*20
    df.to_csv(out/'validation.csv', index=False)
    scores = df.groupby('arm').agg(success=('success','mean'), timeout=('timeout','mean'))
    nominal = df[(df.wind == 0) & (df.turb == 0)].groupby('arm').success.mean()
    strong = df[(df.wind == 20) & (df.turb == 2)].groupby('arm').success.mean()
    eligible = [s for s in candidates() if nominal[s['name']] >= nominal.D0-.03000001
                and strong[s['name']] >= strong.D0-.03000001
                and scores.loc[s['name'],'timeout'] <= scores.loc['D0','timeout']+.03000001]
    if not eligible:
        selected = dict(name='D0', kind='none', config={})
    else:
        selected = max(eligible, key=lambda s: scores.loc[s['name'],'success'])
    lock = dict(selected=selected, validation_sha=sha(out/'validation.csv'),
                protocol_sha=sha(out/'protocol.json'), eligible=[s['name'] for s in eligible])
    (out/'selected.json').write_text(json.dumps(lock, indent=2), encoding='utf-8')
    print(scores.to_string(), flush=True)
    print('SELECTED', selected, flush=True)


def evaluate(out, workers, fresh=False, fresh_root=FRESH):
    verify(out, require_current=True)
    lock = json.loads((out/'selected.json').read_text())
    if sha(out/'validation.csv') != lock['validation_sha'] or sha(out/'protocol.json') != lock['protocol_sha']:
        raise ValueError('Validation/protocol changed after selection')
    target = out/('fresh_episodes.csv' if fresh else 'episodes.csv')
    if target.exists():
        raise FileExistsError(target)
    selected = {**lock['selected'], 'name': 'selected'}
    specs = [dict(name='D0', kind='none', config={}),
             dict(name='constant', kind='constant', config={'gain': 1.}), selected]
    cohort = 'fresh' if fresh else 'historical'
    seeds = SEEDS
    if fresh:
        fresh_root = Path(fresh_root).resolve()
        frozen = json.loads((fresh_root/'frozen.json').read_text())
        seeds = [s for s, h in frozen]
        for s, h in frozen:
            if sha(model_path(cohort, s, fresh_root)) != h:
                raise ValueError('Fresh model changed')
        (out/'fresh_frozen.json').write_text(json.dumps(frozen, indent=2), encoding='utf-8')
        (out/'fresh_cohort.json').write_text(json.dumps(dict(
            root=str(fresh_root.relative_to(ROOT) if fresh_root.is_relative_to(ROOT) else fresh_root),
            protocol_sha=sha(fresh_root/'protocol.json')), indent=2), encoding='utf-8')
    start = FRESH_TEST_START if fresh else TEST_START
    df = collect([(cohort, s, spec, start, 100, GRID, fresh_root) for spec, s in product(specs, seeds)], workers)
    assert len(df) == len(specs)*len(seeds)*len(GRID)*100
    df.to_csv(target, index=False)
    print(df.groupby('arm').success.mean().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('validate', 'test', 'fresh'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fresh-root', type=Path, default=FRESH,
                        help='Independent from-scratch cohort containing frozen.json and seedN folders')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    if args.phase == 'validate':
        validate(args.output, args.workers)
    else:
        evaluate(args.output, args.workers, fresh=args.phase == 'fresh', fresh_root=args.fresh_root)


if __name__ == '__main__':
    main()
