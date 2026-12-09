"""Explicit, immutable held-out evaluations with model/data provenance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from .common import SCENARIOS, episode, save_csv
from .paths import ROOT, RUNS_DIR
from .provenance import record_provenance
from .contact_env import ENVIRONMENT_VERSIONS
from .common import resolve_environment_version
from .contact_env import contact_parameters
from .measurement import measured_episode


def wilson(successes, n):
    if n <= 0:
        raise ValueError('Wilson interval requires observations')
    rate=successes/n; z=1.96
    center=(rate+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.0,float(center-half)), min(1.0,float(center+half))


def summarize(rows):
    result=[]
    for policy in sorted({r['policy'] for r in rows}):
        for scenario in sorted({r['scenario'] for r in rows}):
            group=[r for r in rows if r['policy']==policy and r['scenario']==scenario]
            if not group:
                continue
            versions={r.get('environment_version','legacy-v3') for r in group}
            if len(versions)!=1:
                raise ValueError('Cannot aggregate different environment versions as one policy/scenario')
            returns=np.array([r['total_return'] for r in group]); n=len(group)
            success=sum(r['success'] for r in group)
            pad=sum(r['pad_success'] for r in group)
            success_ci=wilson(success,n); pad_ci=wilson(pad,n)
            row=dict(policy=policy,group=group[0].get('group',policy),environment_version=next(iter(versions)),
                training_seed=group[0].get('training_seed'),scenario=scenario,n=n,
                mean_return=float(returns.mean()),std_return=float(returns.std(ddof=1)) if n>1 else 0.0,
                median_return=float(np.median(returns)),min_return=float(returns.min()),
                success_rate=success/n,success_ci_low=success_ci[0],success_ci_high=success_ci[1],
                pad_ci_low=pad_ci[0],pad_ci_high=pad_ci[1],
                **{key:float(np.mean([r[key] for r in group])) for key in
                ['pad_success','return_ge_200','length','crashed','out_of_bounds','timeout',
                 'main_steps','side_steps','fuel_penalty','airborne_after_contact']})
            for label in ('pad_landing','off_pad_landing','crashed','out_of_bounds','timeout','other'):
                row[f'outcome_{label}']=sum(r['outcome']==label for r in group)/n
            row['contact_n']=sum(r['first_contact_step'] is not None for r in group)
            if 'physical_pad_success' in group[0]:
                physical=sum(r['physical_pad_success'] for r in group)
                row['physical_pad_success']=physical/n
                row['physical_pad_ci_low'],row['physical_pad_ci_high']=wilson(physical,n)
                row['stable_center_outside']=float(np.mean([r['stable_center_outside'] for r in group]))
                row['center_in_pad']=float(np.mean([r['center_in_pad'] for r in group]))
            for field in ('first_contact_vx','first_contact_vy','first_contact_angle'):
                values=[abs(r[field]) for r in group if r[field] is not None]
                row[f'mean_abs_{field}']=float(np.mean(values)) if values else None
            result.append(row)
    return result


def evaluate_policy(task):
    specification,scenario,episodes,seed_start,*versions=task
    environment_version=versions[0] if versions else 'legacy-v3'
    torch.set_num_threads(1)
    policy=(specification['kind'] if specification['kind'] in ('random','heuristic')
            else PPO.load(specification['resolved_model'],device='cpu'))
    rows=[]
    env=None
    try:
        from .common import make_env
        env=make_env(scenario,environment_version=environment_version)
        for seed in range(seed_start,seed_start+episodes):
            record,_=measured_episode(policy,seed,scenario,env=env)
            rows.append(dict(policy=specification['name'],group=specification['group'],
                             training_seed=specification.get('training_seed'),**record))
    finally:
        if env is not None:
            env.close()
    return rows


def main():
    p=argparse.ArgumentParser()
    selection=p.add_mutually_exclusive_group(required=True)
    selection.add_argument('--protocol',type=Path,help='Predefined study protocol')
    selection.add_argument('--policies',nargs='+',help='Explicit original run names, random, or heuristic')
    p.add_argument('--output',type=Path,required=True,help='New directory; existing output is never overwritten')
    p.add_argument('--scenarios',nargs='+',choices=list(SCENARIOS))
    p.add_argument('--episodes',type=int)
    p.add_argument('--seed-start',type=int)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--environment-version',choices=ENVIRONMENT_VERSIONS)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(f'Evaluation output already exists: {a.output}')
    try:
        protocol=json.loads(a.protocol.read_text(encoding='utf-8')) if a.protocol else None
        if protocol is not None and (not isinstance(protocol,dict) or
                not isinstance(protocol.get('final_test'),dict) or
                not isinstance(protocol.get('policies'),list)):
            p.error('Protocol requires final_test object and policies list')
    except (OSError,ValueError) as error:
        p.error(f'Cannot read protocol: {error}')
    try:
        environment_version=resolve_environment_version(protocol,a.environment_version)
    except ValueError as error:
        p.error(str(error))
    if a.policies and any(name not in ('random','heuristic') and
            (name in ('.','..') or '/' in name or '\\' in name) for name in a.policies):
        p.error('Run names must be single directory names; use --protocol for explicit model paths')
    test=protocol['final_test'] if protocol else {}
    episodes=a.episodes if a.episodes is not None else test.get('episodes_per_policy_scenario',100)
    seed_start=a.seed_start if a.seed_start is not None else test.get('seed_start',20000)
    scenarios=a.scenarios or list(test.get('scenarios',{'nominal':{},'wind':{}}))
    if type(episodes) is not int or type(seed_start) is not int or episodes<1 or a.workers<1 or seed_start<0:
        p.error('Positive episodes/workers and non-negative seed start required')
    policies=protocol['policies'] if protocol else [dict(name=name,
        kind=name if name in ('random','heuristic') else 'ppo',group=name,training_seed=None,
        **({} if name in ('random','heuristic') else {'model':str(RUNS_DIR/name/'best_model.zip')}))
        for name in a.policies]
    if not policies or any(not isinstance(spec,dict) or
            not isinstance(spec.get('name'),str) or not spec['name'].strip() or
            spec.get('kind') not in ('random','heuristic','ppo') or
            not isinstance(spec.get('group'),str) or
            (spec['kind']=='ppo' and not isinstance(spec.get('model'),str)) for spec in policies):
        p.error('Policies must be non-empty, with name, group, kind (random/heuristic/ppo) and PPO model path')
    if len({x['name'] for x in policies})!=len(policies) or len(set(scenarios))!=len(scenarios):
        p.error('Policy and scenario names must be unique')
    if not scenarios or any(s not in SCENARIOS for s in scenarios):
        p.error('Unknown scenario in protocol')
    if protocol:
        for scenario in scenarios:
            if scenario not in test['scenarios'] or test['scenarios'][scenario] != SCENARIOS[scenario]:
                raise ValueError(f'Scenario changed since protocol was saved: {scenario}')
    for spec in policies:
        if spec['kind']=='ppo':
            model=Path(spec['model'])
            model=model if model.is_absolute() else ROOT/model
            try:
                spec['model_sha256']=hashlib.sha256(model.read_bytes()).hexdigest()
            except OSError as error:
                p.error(f'Cannot read model: {error}')
            spec['resolved_model']=str(model)
    # Preflight all model paths before creating an output directory.
    a.output.mkdir(parents=True,exist_ok=False)
    provenance=record_provenance(a.output)
    start=time.time()
    config=dict(environment_version=environment_version,contact_parameters=contact_parameters(environment_version),
        episodes_per_policy_scenario=episodes,seed_start=seed_start,scenarios={s:SCENARIOS[s] for s in scenarios},
        policies=[{k:v for k,v in spec.items() if k!='resolved_model'} for spec in policies],
        protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest() if a.protocol else None,
        git_commit=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True).stdout.strip(),
        python=platform.python_version(),deterministic_actions=True,
        provenance_file='provenance.json',git_dirty=provenance['git_dirty'],versions=provenance['versions'],
        source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                       for name in ('evaluate.py','common.py')})
    (a.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    tasks=[(spec,scenario,episodes,seed_start,environment_version) for spec in policies for scenario in scenarios]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for batch in pool.map(evaluate_policy,tasks):
            rows.extend(batch)
            save_csv(a.output/'episodes.csv',rows)
            item=summarize(batch)[0]
            print(json.dumps({k:item[k] for k in ('policy','scenario','mean_return','pad_success','n')}),flush=True)
    summaries=summarize(rows)
    save_csv(a.output/'summary.csv',summaries)
    (a.output/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    (a.output/'completed.json').write_text(json.dumps(dict(episodes=len(rows),
        policy_scenario_groups=len(tasks),elapsed_seconds=time.time()-start),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
