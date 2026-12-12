"""Independent reconstruction of the complete historical control pipeline.

Only seed-local freshly trained checkpoints feed training/calibration. Historical
weights are loaded solely as a separately labelled final-test reference.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
from functools import partial
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from .adaptive import CompensationConfig
from .axis_adaptive import AxisCompensator, AxisConfig
from .common import make_env
from .hover import HoverWindow, expand_checkpoint
from .landing import landing_state
from .paths import ROOT
from .provenance import record_provenance
from .study_hover_factorial import environment as attitude_environment
from .study_probe import Probe, actor, components, load, sha, WINDOW_MASK
from .train import Validation


STAGES = (
    ('01_nominal', 1048576, 'legacy-v3', 'original', 'nominal', 'uniform', 'final'),
    ('02_goal', 1048576, 'contact-v1', 'goal-v1', 'randomized', 'uniform', 'best'),
    ('03_focused', 1048576, 'contact-v1', 'goal-v1', 'randomized', 'focused-v1', 'best'),
    ('04_descent', 524288, 'friction-v1', 'descent-v1', 'randomized', 'focused-v1', 'best'),
    ('05_hover', 262144, 'friction-v1', 'hover-v1', 'randomized', 'focused-v1', 'best'),
    ('06_attitude', 262144, 'friction-v1', 'descent-v1+uniform-attitude', 'randomized', 'focused-v1', 'best'),
    ('07_window', 262144, 'friction-v1', 'mixed-window', 'randomized', 'focused-v1', 'final'),
    ('08_landing', 262144, 'friction-v1', 'D0', 'randomized', 'focused-v1', 'final'),
)
ARMS = ('none', 'dual', 'force_only')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def local_path(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def stage_model(out, seed, stage):
    spec = next(s for s in STAGES if s[0] == stage)
    return Path(out)/f'seed{seed}'/stage/f'{spec[-1]}_model.zip'


def own_components(out, seed):
    return (actor(load(stage_model(out, seed, '06_attitude'))),
            actor(load(stage_model(out, seed, '07_window'))))


def expand_five(source, destination, env):
    """Preserve all existing actor/critic parameters and Adam state at 10->15."""
    model = load(source)
    if model.observation_space.shape != (10,) or env.observation_space.shape != (15,):
        raise ValueError('Expected a 10-to-15 input expansion')
    params = model.get_parameters()
    opt = params['policy.optimizer']
    names = list(dict(model.policy.named_parameters()))
    for key in ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight'):
        idx = opt['param_groups'][0]['params'][names.index(key)]
        for mapping, k in [(params['policy'], key), *((opt['state'][idx], m) for m in ('exp_avg', 'exp_avg_sq'))]:
            mapping[k] = torch.nn.functional.pad(mapping[k], (0, 5))
    model.observation_space = env.observation_space
    model._setup_model()
    model.set_parameters(params)
    model.save(destination)


def initialize(out, smoke=False):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    seeds = [201] if smoke else list(range(201, 206))
    stages = [dict(name=n, steps=16384 if smoke else steps, environment=e, reward=r,
                   domain=d, distribution=w, checkpoint=c) for n, steps, e, r, d, w, c in STAGES]
    p = dict(version='full-pipeline-v1', smoke=smoke, training_seeds=seeds,
        stages=stages, steps_per_seed=sum(s['steps'] for s in stages),
        training_origin='Random PPO network and empty optimizer in 01_nominal. All later parents are seed-local.',
        lineage='nominal final -> goal best -> focused best -> descent best -> hover best -> attitude best; attitude expands to window and landing initial; trained window controls phase 1.',
        history_note='Reconstructs the deployed historical pipeline, including its legacy pretraining and guidance stages. This is not evidence that each historical stage independently helped; final physics is always friction-v1.',
        validation=dict(stage_starts={s['name']:700000+i*1000 for i,s in enumerate(stages)},
                        stage_episodes=[2]*8 if smoke else [10,50,50,25,25,25,0,0],
                        stage_every=[16384]*8 if smoke else [65536]*3+[131072]*3+[0,0],
                        checkpoint_rule='01 final, 02-06 physical-pad selected (nominal>=90%, then wind mean); 07-08 fixed final; all ties keep first'),
        calibration=dict(start=720000,count=2 if smoke else 40,
                         validation_start=725000,validation_count=2 if smoke else 20,
                         per_seed=True,grid=[[w,t] for w,t in product((0,5,10,15,20),(0,1,2))],
                         truth='Simulation force/moment labels used ONLY for offline calibration and diagnostic scoring; never read by online controller.'),
        final_test=dict(start=730000,count=2 if smoke else 100,
                        grid=[[0,0],[20,2]] if smoke else [[w,t] for w,t in product((0,5,10,15,20),(0,1,2))],
                        historical_seeds=[42] if smoke else [42,43,44],arms=list(ARMS)),
        compensation=CompensationConfig(gain=1.,alpha=.1,tracking_gain=.25,warmup=3,fade_height=.15).to_dict(),
        acceptance=dict(primary='force_only minus dual within new full-pipeline seeds',minimum_gain_pp=1.,
                        ci95_lower_gt=0.,positive_seeds_min=1 if smoke else 3,nominal_strong_drop_limit_pp=3.,timeout_rise_limit_pp=3.,
                        secondary='force_only minus none; >=3pp and same guards; separate secondary evidence, not a second route to primary acceptance'),
        stopping='One frozen complete training budget per seed; no dropping weak seeds or tuning on final test. Nonconvergence is reported, not hidden.',
        demo=dict(model=seeds[0],seed=730000,grids=[[0,0],[15,1],[20,2]],selection='Fixed before training, regardless of outcome'),
        historical_reference='Descriptive only: same new environment test seeds, separately averaged; different training seeds/platform history, not a paired causal estimate.')
    write(out/'protocol.json',p)
    # Freeze computational sources, excluding the unrelated local rejected experiments.
    tracked = subprocess.check_output(['git','ls-files','lunarlander/*.py'],cwd=ROOT,text=True).splitlines()
    sources = [ROOT/n for n in tracked]+[Path(__file__)]
    record_provenance(out,sources=sorted(set(sources)))
    return p


def verify_sources(out):
    p = read(Path(out)/'protocol.json')
    provenance = read(Path(out)/'provenance.json')
    for n,digest in provenance['source_sha256'].items():
        if sha(ROOT/n)!=digest or sha(Path(out)/'source'/n)!=digest:
            raise ValueError(f'Computational source changed: {n}')
    return p


def parent_for(out, seed, idx):
    if idx==0:return None
    if idx==4:return Path(out)/f'seed{seed}'/'transitions/hover_initial.zip'
    if idx in (6,7):return Path(out)/f'seed{seed}'/'transitions/window_initial.zip'
    return stage_model(out, seed, STAGES[idx-1][0])


def prepare_transition(out, seed, idx):
    if idx not in (4,6):return
    folder=Path(out)/f'seed{seed}'/'transitions';folder.mkdir(exist_ok=True)
    source=stage_model(out,seed,STAGES[idx-1][0]);target=parent_for(out,seed,idx)
    meta=target.with_suffix('.json')
    if target.exists():
        saved=read(meta)
        if saved['source_sha']!=sha(source) or saved['expanded_sha']!=sha(target):raise ValueError('Changed transition')
        return
    if idx==4:
        env=HoverWindow(make_env(environment_version='friction-v1'))
        try:expand_checkpoint(source,target,env)
        finally:env.close()
    else:
        env=Probe('mixed',actor(load(source)))
        try:expand_five(source,target,env)
        finally:env.close()
    write(meta,dict(source=local_path(source),source_sha=sha(source),expanded_sha=sha(target),
                    transformation='Zero-pad input weights and Adam moments; retain all old parameters'))


def verify_stage(out, seed, idx, spec):
    folder=Path(out)/f'seed{seed}'/spec['name'];done=read(folder/'completed.json');c=read(folder/'config.json')
    parent=parent_for(out,seed,idx)
    if c['seed']!=seed or done['actual_steps']!=spec['steps']:raise ValueError('Seed or budget mismatch')
    if parent is None:
        if c['initialization'] is not None or c['initial_model_timesteps']!=0:raise ValueError('Not a random start')
    else:
        if not parent.resolve().is_relative_to((Path(out)/f'seed{seed}').resolve()):raise ValueError('Cross-seed or historical initialization')
        if c['initialization']['sha256']!=sha(parent):raise ValueError('Changed parent checkpoint')
    for kind in ('best','final'):
        if sha(folder/f'{kind}_model.zip')!=done[f'{kind}_sha256']:raise ValueError('Changed stage checkpoint')
    if idx in range(1,6):
        history=pd.read_csv(folder/'validation.csv')
        keys=[tuple(json.loads(x)) for x in history.selection_key]
        best=read(folder/'best_checkpoint.json')
        if best['timesteps']!=int(history.iloc[keys.index(max(keys))].timesteps):raise ValueError('Validation selection mismatch')
    return done


def custom_stage(out,seed,idx,spec,p,folder):
    source=parent_for(out,seed,idx)
    if idx==5:
        factory=partial(attitude_environment,'uniform',training=True)
    else:
        prefix=actor(load(stage_model(out,seed,'06_attitude')))
        window=actor(load(stage_model(out,seed,'07_window'))) if idx==7 else None
        factory=partial(Probe,'D0' if idx==7 else 'mixed',prefix,window)
    env=make_vec_env(factory,n_envs=16,seed=seed,monitor_dir=str(folder/'monitor'))
    try:
        model=PPO.load(source,env=env,device='cpu',seed=seed)
        initial_steps=model.num_timesteps
        c=dict(seed=seed,requested_steps=spec['steps'],initialization=dict(path=local_path(source),sha256=sha(source),retains_optimizer=True),
               initial_model_timesteps=initial_steps,stage=spec,observation=int(model.observation_space.shape[0]),actions=4,
               n_envs=16,n_steps=model.n_steps,batch_size=model.batch_size,n_epochs=model.n_epochs,
               checkpoint_rule='validation physical-pad' if idx==5 else 'fixed final update')
        write(folder/'config.json',c)
        model.set_logger(configure(str(folder),['csv']))
        cb=Validation(folder,p['validation']['stage_every'][idx],('nominal','wind','combined_20_2'),
            p['validation']['stage_starts'][spec['name']],p['validation']['stage_episodes'][idx],
            'friction-v1','physical-pad',evaluation_factory=partial(attitude_environment,'uniform')) if idx==5 else None
        started=time.time();model.learn(spec['steps'],callback=cb)
        model.save(folder/'final_model')
        if idx!=5:shutil.copyfile(folder/'final_model.zip',folder/'best_model.zip')
        write(folder/'completed.json',dict(actual_steps=model.num_timesteps,n_updates=model._n_updates,
              initial_model_timesteps=initial_steps,best_sha256=sha(folder/'best_model.zip'),final_sha256=sha(folder/'final_model.zip'),
              elapsed_seconds=time.time()-started))
    finally:env.close()


def train_seed(job):
    out,seed=job;out=Path(out);p=verify_sources(out);torch.set_num_threads(1)
    (out/f'seed{seed}').mkdir(exist_ok=True)
    for idx,spec in enumerate(p['stages']):
        folder=out/f'seed{seed}'/spec['name']
        if (folder/'completed.json').exists():
            verify_stage(out,seed,idx,spec);continue
        if folder.exists():raise FileExistsError(f'Incomplete stage exists: {folder}; preserve and investigate before restarting')
        prepare_transition(out,seed,idx);folder.mkdir()
        print(f'START seed={seed} stage={spec["name"]} steps={spec["steps"]}',flush=True)
        with (folder/'stdout.log').open('w',encoding='utf-8') as stdout,(folder/'stderr.log').open('w',encoding='utf-8') as stderr:
            if idx<5:
                v=p['validation'];scenes=['nominal'] if idx==0 else ['nominal','wind','wind_only_20'] if idx<3 else ['nominal','wind','combined_20_2']
                command=[sys.executable,'-u','-m','lunarlander.train','--seed',str(seed),'--steps',str(spec['steps']),
                    '--run-dir',str(folder),'--environment-version',spec['environment'],'--reward-version',spec['reward'],
                    '--domain',spec['domain'],'--wind-distribution',spec['distribution'],
                    '--selection','return' if idx==0 else 'physical-pad','--validation-scenarios',*scenes,
                    '--validation-seed-start',str(v['stage_starts'][spec['name']]),'--validation-episodes',str(v['stage_episodes'][idx]),
                    '--validation-every',str(v['stage_every'][idx])]
                parent=parent_for(out,seed,idx)
                if parent is not None:command+=['--init-model',str(parent)]
                subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,check=True)
            else:
                with redirect_stdout(stdout),redirect_stderr(stderr):custom_stage(out,seed,idx,spec,p,folder)
        verify_stage(out,seed,idx,spec)
        print(f'DONE seed={seed} stage={spec["name"]}',flush=True)
    return seed


def collect_calibration(out,seed,start,count,grids):
    prefix,window=own_components(out,seed);rows=[];samples=[];coverage=[]
    for w,t in grids:
        for mode in ('D0','H0'):
            env=Probe(mode,prefix,window,grid=(w,t),telemetry=True)
            try:
                for ep in range(start,start+count):
                    obs,_=env.reset(seed=ep)
                    while True:
                        obs,_,term,trunc,_=env.step(0)
                        if env.phase==2 or term or trunc:break
                    coverage.append(dict(model=seed,seed=ep,wind=w,turb=t,mode=mode,samples=len(env.records)))
                    if len(env.records)!=10:continue
                    x,y,truth=zip(*env.records)
                    samples.append((w,t,np.asarray(x),np.asarray(y),np.asarray(truth)))
            finally:env.close()
    return samples,coverage


def calibrate_seed(job):
    out,seed=job;out=Path(out);p=verify_sources(out);torch.set_num_threads(1)
    for idx,spec in enumerate(p['stages']):verify_stage(out,seed,idx,spec)
    folder=out/f'seed{seed}'/'calibration'
    if folder.exists():
        meta=read(folder/'completed.json')
        if sha(folder/'estimator.npz')!=meta['estimator_sha256']:raise ValueError('Changed estimator')
        return seed
    folder.mkdir();c=p['calibration']
    train,coverage=collect_calibration(out,seed,c['start'],c['count'],c['grid'])
    calm=[(x,y) for w,t,x,y,_ in train if w==t==0]
    if not calm:raise ValueError('No complete calm calibration windows')
    dynamics=np.linalg.lstsq(np.concatenate([a for a,b in calm]),np.concatenate([b for a,b in calm]),rcond=1e-7)[0]
    X=np.asarray([np.r_[1.,np.mean(y-x@dynamics,axis=0)] for w,t,x,y,z in train])
    Y=np.asarray([z.mean(axis=0) for w,t,x,y,z in train])
    scale=np.linalg.lstsq(X,Y,rcond=None)[0]
    np.savez(folder/'estimator.npz',dynamics=dynamics,scale=scale)
    pd.DataFrame(coverage).to_csv(folder/'training_coverage.csv',index=False)
    np.savez_compressed(folder/'training_fit.npz',residual_basis=X,targets=Y)
    val,val_coverage=collect_calibration(out,seed,c['validation_start'],c['validation_count'],c['grid'])
    diag=[]
    for w,t,x,y,z in val:
        estimate=np.clip(np.r_[1.,np.mean(y-x@dynamics,axis=0)]@scale,[-20,-2],[20,2])
        diag.append(dict(wind=w,turb=t,force_true=z[:,0].mean(),force_est=estimate[0],torque_true=z[:,1].mean(),torque_est=estimate[1]))
    pd.DataFrame(diag).to_csv(folder/'validation.csv',index=False)
    pd.DataFrame(val_coverage).to_csv(folder/'validation_coverage.csv',index=False)
    write(folder/'completed.json',dict(model=seed,estimator_sha256=sha(folder/'estimator.npz'),training_windows=len(train),validation_windows=len(val),
          parents={s:sha(stage_model(out,seed,s)) for s in ('06_attitude','07_window')},seed_local=True))
    print(f'CALIBRATED seed={seed} train_windows={len(train)} validation_windows={len(val)}',flush=True)
    return seed


def audit_training(out,calibrated=False):
    out=Path(out);p=verify_sources(out);files={};models={}
    for seed in p['training_seeds']:
        for idx,spec in enumerate(p['stages']):
            verify_stage(out,seed,idx,spec)
            folder=out/f'seed{seed}'/spec['name']
            for name in ('config.json','completed.json','best_model.zip','final_model.zip'):
                f=folder/name;files[f.relative_to(out).as_posix()]=sha(f)
        for name in ('hover_initial','window_initial'):
            folder=out/f'seed{seed}'/'transitions';m=read(folder/f'{name}.json')
            if sha(ROOT/m['source'])!=m['source_sha'] or sha(folder/f'{name}.zip')!=m['expanded_sha']:raise ValueError('Expansion lineage changed')
            for ext in ('json','zip'):
                f=folder/f'{name}.{ext}';files[f.relative_to(out).as_posix()]=sha(f)
        models[str(seed)]={s:sha(stage_model(out,seed,s)) for s in ('06_attitude','07_window','08_landing')}
        if calibrated:
            folder=out/f'seed{seed}'/'calibration';m=read(folder/'completed.json')
            if m['model']!=seed or sha(folder/'estimator.npz')!=m['estimator_sha256']:raise ValueError('Calibration mismatch')
            for s,h in m['parents'].items():
                if sha(stage_model(out,seed,s))!=h:raise ValueError('Calibration parent changed')
            for name in ('estimator.npz','completed.json','training_coverage.csv','training_fit.npz','validation.csv','validation_coverage.csv'):
                f=folder/name;files[f.relative_to(out).as_posix()]=sha(f)
    return dict(passed=True,seed_local_random_starts=True,seeds=p['training_seeds'],
                total_training_steps=p['steps_per_seed']*len(p['training_seeds']),models=models,files=files)


def runtime(out,cohort,seed,grid,render_mode=None):
    if cohort=='full':
        prefix,window=own_components(out,seed);policy=actor(load(stage_model(out,seed,'08_landing')))
        calibration=dict(np.load(Path(out)/f'seed{seed}'/'calibration/estimator.npz'))
    else:
        prefix,window,calibration=components(seed)
        policy=actor(load(ROOT/f'artifacts/active_probe_v1/D0_{seed}.zip'))
    return Probe('D0',prefix,window,grid=grid,render_mode=render_mode),policy,calibration


def replay(env,policy,calibration,config,arm,seed,on_step=None):
    obs,_=env.reset(seed=seed);contacted=False;changed=0;first_step=None
    ctrl=AxisCompensator(calibration,config,AxisConfig(torque_gain=0. if arm=='force_only' else 1.)) if arm!='none' else None
    for step in range(1,1001):
        active=env.phase==2;nominal=policy(obs) if active else 0
        action=ctrl.command(obs,policy) if ctrl and active and not contacted else nominal
        changed+=int(action!=nominal)
        executed=env.prefix(obs[:10]) if env.phase==0 else env.window(obs*WINDOW_MASK) if env.phase==1 else action
        nxt,reward,term,trunc,_=env.step(action)
        if ctrl and active and not contacted:ctrl.update(obs,action,nxt,terminated=term,truncated=trunc)
        contact=bool(any(nxt[6:8]));contacted|=contact
        if contact and first_step is None:first_step=step
        obs=nxt
        if on_step:on_step(env,obs,step,executed,reward,term,trunc)
        if term or trunc:break
    state=landing_state(env.unwrapped,obs,term,trunc)
    return dict(success=int(state['physical_pad_success']),timeout=int(trunc and not term),steps=step,
                fuel=env.combo_fuel,changed=changed,first_step=first_step)


def evaluate_job(job):
    out,cohort,model,arm,wind,turb=job;out=Path(out);p=read(out/'protocol.json');torch.set_num_threads(1)
    folder=out/'evaluation_chunks';name=f'{cohort}_{model}_{arm}_{wind}_{turb}.csv';path=folder/name
    if path.exists():return name
    rows=[];env,policy,cal=runtime(out,cohort,model,(wind,turb))
    try:
        for seed in range(p['final_test']['start'],p['final_test']['start']+p['final_test']['count']):
            result=replay(env,policy,cal,p['compensation'],arm,seed)
            rows.append(dict(cohort=cohort,model=model,arm=arm,wind=wind,turb=turb,seed=seed,**result))
    finally:env.close()
    pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'),index=False)
    path.with_suffix('.tmp').replace(path)
    return name


def evaluate(out,workers):
    out=Path(out);p=verify_sources(out);audit=audit_training(out,calibrated=True)
    historical={}
    for seed in p['final_test']['historical_seeds']:
        for file in (f'artifacts/hover_timing_v1/uniform_{seed}/best_model.zip',
                     f'artifacts/active_probe_v1/window_{seed}.zip',f'artifacts/active_probe_v1/D0_{seed}.zip',
                     'artifacts/active_probe_v1/estimator.npz'):
            historical[file]=sha(ROOT/file)
    lock=dict(protocol_sha256=sha(out/'protocol.json'),new_pipeline=audit,historical_reference=historical)
    lockfile=out/'evaluation_lock.json'
    if lockfile.exists():
        if read(lockfile)!=lock:raise ValueError('Inputs changed after final-test lock')
    else:write(lockfile,lock)
    (out/'evaluation_chunks').mkdir(exist_ok=True)
    jobs=[(str(out),cohort,seed,arm,w,t) for cohort,seeds in [('full',p['training_seeds']),('historical',p['final_test']['historical_seeds'])]
          for seed,arm,(w,t) in product(seeds,ARMS,p['final_test']['grid'])]
    with ProcessPoolExecutor(workers) as pool:
        for i,future in enumerate(as_completed([pool.submit(evaluate_job,j) for j in jobs]),1):
            future.result()
            if i%15==0 or i==len(jobs):print(f'EVALUATED {i}/{len(jobs)} groups',flush=True)
    df=pd.concat([pd.read_csv(out/'evaluation_chunks'/f'{c}_{s}_{a}_{w}_{t}.csv') for _,c,s,a,w,t in jobs],ignore_index=True)
    keys=['cohort','model','arm','wind','turb','seed']
    expected={(c,s,a,w,t,e) for _,c,s,a,w,t in jobs for e in range(p['final_test']['start'],p['final_test']['start']+p['final_test']['count'])}
    if df.duplicated(keys).any() or set(df[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Incomplete paired test')
    if not df.success.isin([0,1]).all() or ((df.success+df.timeout)>1).any():raise ValueError('Invalid outcome')
    df.sort_values(keys).to_csv(out/'episodes.csv',index=False)
    write(out/'evaluation_completed.json',dict(episodes=len(df),sha256=sha(out/'episodes.csv'),lock_sha256=sha(lockfile),complete_pairing=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('init','train','calibrate','evaluate','audit'))
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args();out=a.output.resolve()
    if a.workers<1:parser.error('workers must be positive')
    if a.phase=='init':print(json.dumps(initialize(out,a.smoke),ensure_ascii=False));return
    p=verify_sources(out)
    if a.phase in ('train','calibrate'):
        fn=train_seed if a.phase=='train' else calibrate_seed
        with ProcessPoolExecutor(a.workers) as pool:
            for seed in pool.map(fn,[(str(out),s) for s in p['training_seeds']]):print(f'{a.phase.upper()} COMPLETE seed={seed}',flush=True)
        write(out/f'{a.phase}_audit.json',audit_training(out,calibrated=a.phase=='calibrate'))
    elif a.phase=='evaluate':evaluate(out,a.workers)
    else:print(json.dumps(audit_training(out,calibrated=True),ensure_ascii=False))


if __name__=='__main__':main()
