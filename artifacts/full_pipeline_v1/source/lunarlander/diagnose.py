"""Read-only telemetry for frozen policies on paired developer episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from .common import SCENARIOS, episode, make_env, save_csv
from .paths import ARTIFACTS_DIR, ROOT
from .provenance import record_provenance


def stable_failure_reason(stable, center_inside, both_contact):
    if not stable:
        return 'not_stable'
    if center_inside and both_contact:
        return 'pad_landing'
    if center_inside:
        return 'center_inside_missing_contact'
    return 'center_outside_only' if both_contact else 'center_outside_missing_contact'


def diagnose_episode(policy, seed, scenario='wind', env=None):
    own_env=env is None
    env=make_env(scenario) if own_env else env
    def observe(environment,row):
        raw=environment.unwrapped
        x=float(raw.lander.position.x)
        left,right=float(raw.helipad_x1),float(raw.helipad_x2)
        half=(right-left)/2
        row.update(world_x_m=x,pad_left_m=left,pad_right_m=right,pad_half_width_m=half,
                   pad_offset=(x-(left+right)/2)/half,
                   center_in_pad=int(left<=x<=right),
                   outside_distance_m=max(left-x,0.0,x-right))
    try:
        result,trace=episode(policy,seed,scenario,trace=True,env=env,on_step=observe)
    finally:
        if own_env:
            env.close()
    final=trace[-1]
    center=bool(final['center_in_pad'])
    both=bool(final['left_contact'] and final['right_contact'])
    reason=stable_failure_reason(result['success'],center,both)
    assert (reason=='pad_landing')==bool(result['pad_success'])
    contact=result['first_contact_step']
    low=[row for row in trace if row['step']<(contact or len(trace)+1) and 0<=row['y']<=0.3]
    result.update(center_in_pad=int(center),both_legs_contact=int(both),
        final_left_contact=int(final['left_contact']),final_right_contact=int(final['right_contact']),
        stable_failure_reason=reason,final_pad_offset=final['pad_offset'],
        final_outside_distance_m=final['outside_distance_m'],pad_half_width_m=final['pad_half_width_m'],
        first_contact_pad_offset=None if contact is None else trace[contact-1]['pad_offset'],
        first_contact_center_in_pad=None if contact is None else trace[contact-1]['center_in_pad'],
        low_altitude_n=len(low),
        low_altitude_mean_abs_vx=float(np.mean([abs(row['vx']) for row in low])) if low else None,
        low_altitude_mean_abs_angle=float(np.mean([abs(row['angle']) for row in low])) if low else None,
        low_altitude_mean_abs_pad_offset=float(np.mean([abs(row['pad_offset']) for row in low])) if low else None,
        main_duty=result['main_steps']/len(trace),side_duty=result['side_steps']/len(trace),
        engine_duty=(result['main_steps']+result['side_steps'])/len(trace),
        action_switches=sum(a['action']!=b['action'] for a,b in zip(trace,trace[1:])),
        post_contact_steps=0 if contact is None else len(trace)-contact+1)
    result['action_switch_rate']=result['action_switches']/max(len(trace)-1,1)
    return result,trace


def collect_model(task):
    spec,scenarios,seeds,output=task
    torch.set_num_threads(1)
    policy=PPO.load(spec['model'],device='cpu')
    rows=[]
    for scenario in scenarios:
        env=make_env(scenario)
        try:
            for seed in seeds:
                result,trace=diagnose_episode(policy,seed,scenario,env=env)
                relative=Path('traces')/spec['name']/scenario/f'{seed}.csv.gz'
                target=Path(output)/relative
                target.parent.mkdir(parents=True,exist_ok=True)
                # Fixed gzip metadata makes repeated diagnostic evidence reproducible.
                with target.open('wb') as raw:
                    with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
                        import io
                        with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as stream:
                            writer=csv.DictWriter(stream,fieldnames=list(trace[0]))
                            writer.writeheader(); writer.writerows(trace)
                rows.append(dict(policy=spec['name'],group=spec['group'],training_seed=spec['training_seed'],
                                 trace_file=relative.as_posix(),**result))
        finally:
            env.close()
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,default=ARTIFACTS_DIR/'wind_study_v1')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--episodes',type=int,default=50)
    parser.add_argument('--seed-start',type=int,default=90000)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.workers<1 or args.episodes<1 or args.seed_start<90000:
        parser.error('Positive workers/episodes and developer seeds >=90000 required')
    study_protocol=args.study/'protocol.json'
    study=json.loads(study_protocol.read_text(encoding='utf-8'))
    seeds=list(range(args.seed_start,args.seed_start+args.episodes))
    scenarios=['nominal','wind','wind_only_20']
    models=[]
    for training_seed in study['train_seeds']:
        for group in ('control','dr'):
            path=(args.study/'runs'/f'{group}_seed{training_seed}'/'best_model.zip').resolve()
            models.append(dict(name=f'{group}_seed{training_seed}',group=group,training_seed=training_seed,
                               model=str(path),model_relative_to_repo=path.relative_to(ROOT).as_posix()
                               if path.is_relative_to(ROOT) else None,
                               model_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    args.output.mkdir(parents=True,exist_ok=False)
    record_provenance(args.output)
    protocol=dict(purpose='Developer failure diagnosis; not a new held-out efficacy test',
        models=models,episode_seeds=seeds,scenarios={s:SCENARIOS[s] for s in scenarios},
        source_study_protocol_sha256=hashlib.sha256(study_protocol.read_bytes()).hexdigest(),
        expected_episodes=len(models)*len(scenarios)*len(seeds),deterministic_actions=True,
        low_altitude='0 <= observation y <= 0.3 strictly before first leg contact',
        units='pad_offset: pad half-widths; outside distance: Box2D world meters; velocities: environment scaled units; angle: radians',
        observation_timing='Trace geometry/states are post-action. Original first-contact vx/vy/angle are previous pre-contact observation.',
        cases='First (training_seed, episode_seed) matching each predefined category; absent cases are reported.',
        read_only_telemetry=True,training_performed=False)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    started=time.time(); rows=[]
    tasks=[(model,scenarios,seeds,str(args.output)) for model in models]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(collect_model,tasks):
            rows.extend(batch)
            save_csv(args.output/'episodes.csv',rows)
            print(json.dumps(dict(policy=batch[0]['policy'],episodes=len(batch),collected=len(rows))),flush=True)
    assert len(rows)==protocol['expected_episodes']
    (args.output/'completed.json').write_text(json.dumps(dict(episodes=len(rows),
        elapsed_seconds=time.time()-started),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
