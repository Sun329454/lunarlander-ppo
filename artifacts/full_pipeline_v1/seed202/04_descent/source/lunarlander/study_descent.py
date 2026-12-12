"""Paired high-friction PPO study: goal-v1 versus descent-v1.

The protocol is written before training; held-out seeds never select models.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from .hover import CONFIG as HOVER_CONFIG, HoverWindow, expand_checkpoint
from .paths import ROOT
from .common import make_env, save_csv
from .descent import DESCENT_CONFIG, descent_reference
from .rewards import (ATTITUDE_CONFIG, LATERAL_CONFIG, OUTWARD_CONFIG,
                      outward_components, pad_bounds_normalized)
from .friction_diagnostics import contact_episode
from .provenance import record_provenance
from .study_reward import read_json, write_json, sha
from .stratified import selection_key


def train(args):
    root=args.study.resolve()
    if root.exists(): raise FileExistsError(root)
    seeds=[42,43,44] if not args.smoke else [42]
    settings = {
        'descent-v1': (524288, 'wind', DESCENT_CONFIG, 98000, 100000, 99000),
        'attitude-v1': (262144, 'combined_20_2', ATTITUDE_CONFIG, 118000, 120000, 119000),
        'lateral-v1': (262144, 'combined_20_2', LATERAL_CONFIG, 138000, 140000, 139000),
        'hover-v1': (262144, 'combined_20_2', HOVER_CONFIG, 218000, 220000, 219000),
        'outward-v1': (262144, 'combined_20_2', OUTWARD_CONFIG, 158000, 160000, 159000),
    }
    steps, primary_scene, guidance, validation_start, test_start, smoke_start = settings[args.candidate]
    if args.smoke:
        steps, test_start = 16384, smoke_start
    initial={str(s):dict(path=f'artifacts/wind_focus_v1/runs/focused_seed{s}/best_model.zip') for s in seeds}
    root.mkdir(parents=True)
    if args.candidate == 'hover-v1':
        from .hover_diagnostic import diagnose
        for seed in seeds:
            source=ROOT/f'artifacts/descent_v1/runs/guided_seed{seed}/best_model.zip'
            target=root/f'initial_seed{seed}.zip'
            env=HoverWindow(make_env(environment_version='friction-v1'))
            expand_checkpoint(source,target,env)
            env.close()
            initial[str(seed)]=dict(path=str(target), source=str(source), source_sha256=sha(source))
    for item in initial.values(): item['sha256']=sha(ROOT/item['path'])
    p=dict(purpose=f'paired pilot of {args.candidate}; no inference action override',
        environment_version='friction-v1',wind_distribution='focused-v1',smoke=args.smoke,
        training_seeds=seeds,additional_steps_per_run=steps,initialization=initial,
        groups={'baseline':'hover-control-v1' if args.candidate=='hover-v1' else 'goal-v1','guided':args.candidate},
        guidance=guidance,
        validation=dict(seed_start=validation_start,episodes=25 if not args.smoke else 2,
                        every=131072 if not args.smoke else 16384,
                        scenarios=['nominal','wind','combined_20_2']),
        test=dict(seed_start=test_start,episodes=100 if not args.smoke else 2,
                  scenarios=['nominal','wind','wind_only_20','combined_20_2'],
                  **({'approach_heights': [0.30, 0.15]} if args.candidate in ('lateral-v1', 'outward-v1', 'hover-v1') else {})),
        demos=dict(training_seed=42,episode_seed=81000,scenarios=['nominal','wind','combined_20_2']),
        selection='physical-pad; same pre-existing nominal>=90% rule for both groups',
        acceptance=dict(primary=f'{primary_scene} physical_pad_success',minimum_gain_pp=5.,maximum_nominal_loss_pp=3.,
                        minimum_improved_training_seeds=2,maximum_wind_timeout_increase_pp=3.),
        metric_notes=dict(first_contact_speeds='absolute pre-impact normalized velocity, only episodes with foot contact',
            first_contact_points_in_pad='actual first foot/ground manifold points; no contact counts as failure',
            hover_seconds='pre-first-contact time with .08<=y<=.6, abs(x)<=.2, abs(vx)<=.12, abs(vy)<=.05',
            reference='continuous instantaneous reference, not an internal learned policy phase'))
    write_json(root/'protocol.json',p)
    record_provenance(root)
    if args.candidate=='hover-v1':
        diagnose(root,initial)
    tasks=[(group,seed) for seed in seeds for group in p['groups']]
    def one(task):
        group,seed=task; folder=root/'runs'/f'{group}_seed{seed}'; folder.mkdir(parents=True)
        init=initial[str(seed)]; path=ROOT/init['path']
        if sha(path)!=init['sha256']: raise ValueError('Initial model changed')
        v=p['validation']
        cmd=[sys.executable,'-u','-m','lunarlander.train','--seed',str(seed),'--steps',str(steps),
            '--run-dir',str(folder),'--init-model',str(path),'--domain','randomized',
            '--wind-distribution','focused-v1','--environment-version','friction-v1',
            '--reward-version',p['groups'][group],'--selection','physical-pad',
            '--validation-scenarios',*v['scenarios'],'--validation-episodes',str(v['episodes']),
            '--validation-seed-start',str(v['seed_start']),'--validation-every',str(v['every'])]
        print(f'Starting {group} seed {seed}',flush=True)
        with (folder/'stdout.log').open('w',encoding='utf-8') as out,(folder/'stderr.log').open('w',encoding='utf-8') as err:
            subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=err,check=True)
        print(f'Finished {group} seed {seed}',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool: list(pool.map(one,tasks))
    write_json(root/'training_completed.json',dict(runs=len(tasks),steps=len(tasks)*steps))
    write_json(root/'training_audit.json',audit(root))


def audit(root):
    p=read_json(root/'protocol.json'); models={}; pairs={}
    if not (root/'training_completed.json').exists(): raise ValueError('Training incomplete')
    keys=('seed','requested_steps','n_envs','n_steps','batch_size','n_epochs','gamma','gae_lambda',
        'learning_rate','clip_range','ent_coef','vf_coef','max_grad_norm','net_arch','initialization',
        'initial_model_timesteps','environment_version','randomization','terminal_reward',
        'validation_seeds','validation_scenarios','selection','validation_every')
    for seed in p['training_seeds']:
        configs=[]
        for group,reward in p['groups'].items():
            name=f'{group}_seed{seed}'; folder=root/'runs'/name
            c=read_json(folder/'config.json'); done=read_json(folder/'completed.json')
            if done['actual_steps']!=p['additional_steps_per_run']: raise ValueError('Step mismatch')
            if c['reward_version']!=reward or c['initialization']['sha256']!=p['initialization'][str(seed)]['sha256']:
                raise ValueError('Reward or initial model mismatch')
            if reward == 'lateral-v1' and c.get('lateral_guidance') != p['guidance']:
                raise ValueError('Lateral reward parameters differ from the protocol')
            if reward == 'outward-v1' and c.get('outward_guidance') != p['guidance']:
                raise ValueError('Outward reward parameters differ from the protocol')
            history=pd.read_csv(folder/'validation.csv'); entries=[]
            v=p['validation']
            expected={(s,n) for s in v['scenarios'] for n in range(v['seed_start'],v['seed_start']+v['episodes'])}
            for row in history.itertuples():
                records=pd.read_csv(folder/f'validation_{row.timesteps}_post_update.csv')
                if len(records)!=len(expected) or set(records[['scenario','seed']].itertuples(index=False,name=None))!=expected:
                    raise ValueError('Validation matrix mismatch')
                key=selection_key(records.loc[records.scenario=='nominal','physical_pad_success'].mean(),
                    records.loc[records.scenario!='nominal','physical_pad_success'].mean(),records.total_return.mean())
                entries.append((key,row.timesteps))
            best=max(entries,key=lambda entry:entry[0])
            saved=read_json(folder/'best_checkpoint.json')
            if saved['timesteps']!=best[1]: raise ValueError('Checkpoint selection mismatch')
            path=folder/'best_model.zip'
            if sha(path)!=done['best_sha256']: raise ValueError('Checkpoint hash mismatch')
            provenance=read_json(folder/'provenance.json')
            for source,digest in provenance['source_sha256'].items():
                if sha(folder/'source'/source)!=digest: raise ValueError('Source snapshot mismatch')
            configs.append({k:c[k] for k in keys})
            models[name]=dict(path=(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix(),sha256=done['best_sha256'],
                training_seed=seed,group=group,selected_step=best[1])
        if configs[0]!=configs[1]: raise ValueError('Unpaired training settings')
        pairs[str(seed)]=True
    return dict(passed=True,paired_settings=pairs,models=models)


def evaluate_one(task):
    spec,test,version=task; torch.set_num_threads(1)
    path=ROOT/spec['path']
    if sha(path)!=spec['sha256']: raise ValueError('Frozen model changed')
    policy=PPO.load(path,device='cpu'); rows=[]
    approach_heights = test.get('approach_heights', ())
    for scene in test['scenarios']:
        env=make_env(scene,environment_version=version)
        if policy.observation_space.shape == (10,):
            env=HoverWindow(env)
        try:
            for seed in range(test['seed_start'],test['seed_start']+test['episodes']):
                telemetry=dict(hover_steps=0,precontact_steps=0,alignment_steps=0,velocity_error_sum=0.)
                contacted=False
                prior_height = None
                crossings = {}
                def observe(environment,row):
                    nonlocal contacted, prior_height
                    obs=[row[k] for k in ('x','y','vx','vy','angle','angular_velocity','left_contact','right_contact')]
                    contacted=contacted or bool(obs[6] or obs[7])
                    if contacted: return
                    for height in approach_heights:
                        if (height not in crossings and prior_height is not None
                                and prior_height > height >= obs[1]):
                            lower, upper = pad_bounds_normalized(environment.unwrapped)
                            error = obs[0] - (lower + upper) / 2
                            edge, speed = outward_components(obs[0], obs[2], (lower, upper))
                            crossings[height] = (
                                abs(error), int(error * obs[2] > 0),
                                int(not lower <= obs[0] <= upper), row['step'],
                                int(edge > 0 and speed > 0), speed if edge > 0 else 0.,
                            )
                    prior_height = obs[1]
                    ref=descent_reference(obs)
                    telemetry['precontact_steps']+=1
                    telemetry['alignment_steps']+=int(ref['guidance_phase']=='align')
                    telemetry['velocity_error_sum']+=abs(obs[3]-ref['target_vy'])
                    telemetry['hover_steps']+=int(.08<=obs[1]<=.6 and abs(obs[0])<=.2 and abs(obs[2])<=.12 and abs(obs[3])<=.05)
                record=contact_episode(policy,seed,scene,env,on_step=observe)
                if isinstance(env,HoverWindow):
                    record.update(env.stats)
                record.update(group=spec['group'],training_seed=spec['training_seed'],
                    hover_seconds=telemetry['hover_steps']/50.,alignment_seconds=telemetry['alignment_steps']/50.,
                    mean_reference_vy_error=telemetry['velocity_error_sum']/max(1,telemetry['precontact_steps']),
                    first_contact_abs_vx=abs(record['first_contact_vx']) if record['first_contact_vx'] is not None else None,
                    first_contact_abs_vy=abs(record['first_contact_vy']) if record['first_contact_vy'] is not None else None,
                    first_contact_abs_angle=abs(record['first_contact_angle']) if record['first_contact_angle'] is not None else None,
                    had_foot_contact=int(record['first_contact_step'] is not None),
                    first_touch_on_pad=int(record['first_contact_points_in_pad']==1))
                for height in approach_heights:
                    suffix = f'{round(100 * height):02d}'
                    error, outward, outside, _, edge_outward, edge_speed = crossings.get(height, (None,) * 6)
                    record.update({f'crossed_{suffix}': int(height in crossings),
                                   f'x_error_{suffix}': error, f'outward_{suffix}': outward,
                                   f'outside_{suffix}': outside, f'edge_outward_{suffix}': edge_outward,
                                   f'edge_outward_speed_{suffix}': edge_speed})
                if approach_heights:
                    high, low = approach_heights
                    paired = high in crossings and low in crossings and crossings[high][3] < crossings[low][3]
                    record['paired_crossings'] = int(paired)
                    record['x_error_grew'] = int(crossings[low][0] > crossings[high][0]) if paired else None
                rows.append(record)
        finally: env.close()
    return rows


def evaluate(args):
    root=args.study.resolve(); p=read_json(root/'protocol.json'); checked=audit(root)
    output=root/'evaluation'
    if output.exists(): raise FileExistsError(output)
    output.mkdir(); write_json(output/'frozen_models.json',checked['models'])
    record_provenance(output)
    tasks=[(spec,p['test'],p['environment_version']) for spec in checked['models'].values()]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(evaluate_one,tasks):
            rows.extend(batch); print(f'Evaluated {len(rows)} episodes',flush=True)
    data=pd.DataFrame(rows)
    expected={(g,t,s,n) for g in p['groups'] for t in p['training_seeds'] for s in p['test']['scenarios']
              for n in range(p['test']['seed_start'],p['test']['seed_start']+p['test']['episodes'])}
    if len(data)!=len(expected) or set(data[['group','training_seed','scenario','seed']].itertuples(index=False,name=None))!=expected:
        raise ValueError('Incomplete held-out pairing')
    save_csv(output/'episodes.csv',rows)
    metrics=['physical_pad_success','first_touch_on_pad','crashed','timeout','length','fuel_penalty',
        'hover_seconds','alignment_seconds','mean_reference_vy_error','first_contact_abs_vx',
        'first_contact_abs_vy','first_contact_abs_angle','had_foot_contact','liftoff_events','contact_slip_estimate_m']
    if p['test'].get('approach_heights'):
        metrics.extend(['crossed_30', 'x_error_30', 'outward_30', 'outside_30',
                        'crossed_15', 'x_error_15', 'outward_15', 'outside_15',
                        'paired_crossings', 'x_error_grew',
                        'edge_outward_30', 'edge_outward_speed_30',
                        'edge_outward_15', 'edge_outward_speed_15'])
    aggregate=data.groupby(['scenario','group'])[metrics].mean().reset_index()
    per_seed=data.groupby(['scenario','group','training_seed'])[metrics].mean().reset_index()
    aggregate.to_csv(output/'aggregate.csv',index=False,encoding='utf-8-sig')
    per_seed.to_csv(output/'per_seed.csv',index=False,encoding='utf-8-sig')
    primary_scene=p['acceptance']['primary'].split()[0]
    wind=data[data.scenario==primary_scene].pivot(index='training_seed',columns=['group','seed'],values='physical_pad_success')
    baseline=wind['baseline'].to_numpy(); guided=wind['guided'].to_numpy(); differences=guided-baseline
    rng=np.random.default_rng(20731); boot=[]
    for _ in range(10000):
        indices=rng.integers(0,len(differences),len(differences)); episodes=rng.integers(0,differences.shape[1],differences.shape[1])
        boot.append(differences[np.ix_(indices,episodes)].mean()*100)
    ci=np.percentile(boot,[2.5,97.5]).tolist()
    table=aggregate.set_index(['scenario','group'])
    delta=lambda scene,metric:float(table.loc[(scene,'guided'),metric]-table.loc[(scene,'baseline'),metric])
    per_training=differences.mean(axis=1)*100
    a=p['acceptance']; primary=delta(primary_scene,'physical_pad_success')*100
    passed=(primary>=a['minimum_gain_pp']-1e-10 and delta('nominal','physical_pad_success')*100>=-a['maximum_nominal_loss_pp']-1e-10
        and int((per_training>0).sum())>=a['minimum_improved_training_seeds']
        and delta(primary_scene,'timeout')*100<=a['maximum_wind_timeout_increase_pp']+1e-10 and not p['smoke'])
    result=dict(episodes=len(data),primary_scenario=primary_scene,primary_delta_pp=primary,paired_bootstrap_95_pp=ci,
        per_training_seed_delta_pp=dict(zip(map(str,p['training_seeds']),per_training.tolist())),
        engineering_criterion_passed=bool(passed),smoke=p['smoke'],promoted_to_default=False,
        limitation='Pilot with three training seeds; terminal target remains final physical-pad rest, not first-touch success')
    write_json(output/'analysis.json',result)
    # Verify selected checkpoints were not changed during final evaluation.
    for spec in checked['models'].values():
        if sha(ROOT/spec['path'])!=spec['sha256']: raise ValueError('Model changed during evaluation')
    write_json(output/'completed.json',dict(episodes=len(data),passed=True))
    print(aggregate.to_string(index=False),flush=True); print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['train','evaluate'])
    parser.add_argument('--study',type=Path,required=True); parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--candidate',choices=['descent-v1','attitude-v1','lateral-v1','outward-v1','hover-v1'],default='descent-v1')
    parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    if args.workers<1: parser.error('workers must be positive')
    {'train':train,'evaluate':evaluate}[args.command](args)


if __name__=='__main__': main()
