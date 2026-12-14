"""Fresh seed-local training DAG, matched controls, paired final evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
PAIRS=[('wind_legacy','nominal_extra'),('stratified_wind','wind_legacy'),('contact_original','legacy_original'),
       ('02_goal','original_control'),('03_focused','uniform_wind_control'),
       ('friction_goal','contact_goal_control'),('04_descent','goal_extra'),
       ('05_hover','hover_control'),('06_attitude','attitude_control'),
       ('attitude_conditional','attitude_control'),('attitude_early','goal_extra'),
       ('lateral','goal_extra'),('outward','goal_extra'),
       ('08_landing','uniform_extra'),('long_window','short_window'),
       ('long_angle','long_window'),('six_actions','long_window'),('six_angle','long_angle')]

def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def stage_specs(smoke=False):
    stages=[]
    def add(name,parent,steps,env='friction-v1',reward='goal-v1',domain='randomized',distribution='focused-v1',kind='standard',arm=None):
        stages.append(dict(name=name,parent=parent,steps=16384 if smoke else steps,environment=env,reward=reward,domain=domain,distribution=distribution,kind=kind,arm=arm))
    add('01_nominal',None,1048576,'legacy-v3','original','nominal','uniform')
    add('nominal_extra','01_nominal',1048576,'legacy-v3','original','nominal','uniform')
    add('wind_legacy','01_nominal',1048576,'legacy-v3','original',distribution='uniform')
    add('stratified_wind','01_nominal',1048576,'legacy-v3','original',distribution='uniform',kind='stratified')
    add('legacy_original','01_nominal',1048576,'legacy-v3','original',distribution='uniform')
    add('contact_original','01_nominal',1048576,'contact-v1','original',distribution='uniform')
    add('original_control','01_nominal',1048576,'contact-v1','original',distribution='uniform')
    add('02_goal','01_nominal',1048576,'contact-v1',distribution='uniform')
    add('uniform_wind_control','02_goal',1048576,'contact-v1',distribution='uniform')
    add('03_focused','02_goal',1048576,'contact-v1')
    add('contact_goal_control','03_focused',524288,'contact-v1')
    add('friction_goal','03_focused',524288)
    add('goal_extra','03_focused',524288)
    add('04_descent','03_focused',524288,reward='descent-v1')
    for n,r in [('attitude_early','attitude-v1'),('lateral','lateral-v1'),('outward','outward-v1')]:add(n,'03_focused',524288,reward=r)
    add('hover_control','04_descent',262144,reward='hover-control-v1',kind='hover')
    add('05_hover','04_descent',262144,reward='hover-v1',kind='hover')
    for n,arm in [('attitude_control','short'),('06_attitude','uniform'),('attitude_conditional','conditional'),('short_window','short'),('long_window','long'),('long_angle','angle'),('six_actions','six'),('six_angle','both')]:
        add(n,'05_hover',262144,kind='attitude',arm=arm)
    add('07_window','06_attitude',262144,kind='window')
    add('08_landing','06_attitude',262144,kind='landing')
    add('uniform_extra','06_attitude',524288,kind='attitude',arm='uniform')
    # Identical configurations share a trained artifact, including optimizer state.
    aliases={'legacy_original':'wind_legacy','original_control':'contact_original',
             'goal_extra':'friction_goal','short_window':'attitude_control'}
    for s in stages:
        if s['name'] in aliases:s['alias']=aliases[s['name']]
    # The D0 control receives the combined window + landing budget in smoke too.
    if smoke:
        next(s for s in stages if s['name']=='01_nominal')['steps']=1048576
        next(s for s in stages if s['name']=='uniform_extra')['steps']=32768
    return stages

def protocol(smoke=False):
    return dict(version='unified-five-seed-v1',smoke=smoke,training_seeds=[201] if smoke else list(range(201,206)),
        stages=stage_specs(smoke),pairs=PAIRS,checkpoint='final for every training node; no final-test selection',
        origin='Random networks in 01_nominal; every descendant uses this run, same seed only',
        physics_comparison='Training physics differs only in the declared contact/friction pairs. All policies are evaluated on both contact-v1 and friction-v1; main algorithm comparisons use friction-v1.',
        banks=dict(validation=dict(start=1510000,count=2 if smoke else 10),calibration=dict(start=1520000,count=2 if smoke else 40),
                   calibration_validation=dict(start=1530000,count=2 if smoke else 20),representation=dict(start=1540000,count=2 if smoke else 12),
                   controller_validation=dict(start=1550000,count=2 if smoke else 20),test=dict(start=1560000,count=2 if smoke else 100)),
        grid=[[0,0],[20,2]] if smoke else [[w,t] for w in (0,5,10,15,20) for t in (0,1,2)],
        bootstrap=dict(draws=20000,seed=20261214,unit='crossed training model and environment seed, retain wind grid',correction='Bonferroni over predeclared training pairs; separate family of 4 control comparisons'),
        compensation=dict(gain=1.,alpha=.1,tracking_gain=.25,warmup=3,fade_height=.15),
        failure_policy='Keep all five seeds and all test failures. Stop and report errors. Resume completed nodes only after source, parent and artifact hash verification.')

def verify_checkpoint(folder,steps,parent_sha):
    d=read(Path(folder)/'completed.json')
    if d['actual_steps']!=steps or d['parent_sha256']!=parent_sha or d['sha256']!=sha(Path(folder)/'final_model.zip'):raise ValueError(f'Changed checkpoint {folder}')
    return d

def init(out,smoke=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);p=protocol(smoke)
    write(out/'protocol.json',p)
    import importlib.metadata,platform,sys
    write(out/'environment.json',dict(python=sys.version,platform=platform.platform(),packages={n:importlib.metadata.version(n) for n in ['torch','stable-baselines3','gymnasium','numpy','Box2D','pandas','pygame-ce']}))
    sources={str(f.relative_to(ROOT)):sha(f) for d in ['lunarlander','third_party'] for f in (ROOT/d).rglob('*.py')}
    write(out/'source_lock.json',dict(files=sources,protocol_sha256=sha(out/'protocol.json')))
    return p

def verify(out):
    lock=read(Path(out)/'source_lock.json')
    if sha(Path(out)/'protocol.json')!=lock['protocol_sha256']:raise ValueError('Protocol changed')
    for n,h in lock['files'].items():
        if sha(ROOT/n)!=h:raise ValueError(f'Source changed {n}')
    return read(Path(out)/'protocol.json')

def model_path(out,seed,name):return Path(out)/f'seed{seed}'/name/'final_model.zip'

def train_factory(spec):
    from .rewards import make_training_env
    from .study_hover_factorial import environment
    if spec['kind']=='stratified':
        from .stratified import make_stratified_env
        return make_stratified_env(environment_version=spec['environment'])
    if spec['kind']=='attitude':return environment(spec['arm'],training=True)
    return make_training_env(domain=spec['domain'],environment_version=spec['environment'],reward_version=spec['reward'],wind_distribution=spec['distribution'])

def train_node(out,seed,spec,p):
    import shutil,torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.logger import configure
    from .study_probe import load,Probe
    from .unified_policy import actor
    from .study_full_pipeline import expand_five
    from .hover import HoverWindow,expand_checkpoint
    from .study_hover_factorial import expand_actions
    from .common import make_env
    folder=Path(out)/f'seed{seed}'/spec['name'];parent=model_path(out,seed,spec['parent']) if spec['parent'] else None
    parent_sha=sha(parent) if parent else None
    if (folder/'completed.json').exists():return verify_checkpoint(folder,spec['steps'],parent_sha)
    if folder.exists():raise FileExistsError(f'Incomplete stage requires investigation {folder}')
    folder.mkdir(parents=True)
    if spec.get('alias'):
        source=model_path(out,seed,spec['alias']);shutil.copyfile(source,folder/'final_model.zip')
        d=read(source.parent/'completed.json')
        write(folder/'config.json',dict(stage=spec,seed=seed,alias_of=spec['alias'],alias_sha256=sha(source)))
        write(folder/'completed.json',dict(actual_steps=spec['steps'],sha256=sha(source),parent_sha256=parent_sha,elapsed_seconds=0,alias_of=spec['alias']))
        return
    kind=spec['kind'];prefix=None
    if kind in ('window','landing'):
        prefix=actor(load(model_path(out,seed,'06_attitude')))
        window=actor(load(model_path(out,seed,'07_window'))) if kind=='landing' else None
        factory=partial(Probe,'D0' if kind=='landing' else 'mixed',prefix,window)
    else:factory=partial(train_factory,spec)
    env=make_vec_env(factory,n_envs=16,seed=seed,monitor_dir=str(folder/'monitor'))
    try:
        source=parent
        if parent:
            old=load(parent);dim=old.observation_space.shape[0];target=env.observation_space.shape[0]
            del old
            if dim!=target:
                source=folder/'expanded_initial.zip'
                if (dim,target)==(8,10):expand_checkpoint(parent,source,env)
                elif (dim,target)==(10,15):expand_five(parent,source,env)
                else:raise ValueError(f'Unsupported expansion {dim} -> {target}')
            model=load(source)
            if model.action_space.n!=env.action_space.n:expand_actions(model,env.action_space)
            model.set_random_seed(seed);model.set_env(env)
        else:
            model=PPO('MlpPolicy',env,seed=seed,device='cpu',n_steps=1024,batch_size=64,n_epochs=4,gamma=.999,gae_lambda=.98,learning_rate=.0003,clip_range=.2,ent_coef=.01,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),activation_fn=torch.nn.Tanh))
        write(folder/'config.json',dict(stage=spec,seed=seed,parent_sha256=parent_sha,initial_steps=model.num_timesteps,random_initialization=parent is None,optimizer_retained=parent is not None,checkpoint='fixed final',n_envs=16,n_steps=1024))
        model.set_logger(configure(str(folder),['csv']))
        start=time.time();model.learn(spec['steps']);model.save(folder/'final_model.zip')
        write(folder/'completed.json',dict(actual_steps=model.num_timesteps,sha256=sha(folder/'final_model.zip'),parent_sha256=parent_sha,elapsed_seconds=time.time()-start))
        verify_checkpoint(folder,spec['steps'],parent_sha)
    finally:env.close()

def train_seed(job):
    import torch
    from contextlib import redirect_stdout,redirect_stderr
    out,seed=job;p=verify(out);torch.set_num_threads(1)
    for s in p['stages']:
        print(f'START seed={seed} stage={s["name"]} steps={s["steps"]}',flush=True)
        logs=Path(out)/'logs';logs.mkdir(exist_ok=True)
        with (logs/f'{seed}_{s["name"]}.log').open('a',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):train_node(out,seed,s,p)
        print(f'DONE seed={seed} stage={s["name"]}',flush=True)
    return seed

def audit(out):
    p=verify(out);rows=[]
    for seed in p['training_seeds']:
        for s in p['stages']:
            parent=model_path(out,seed,s['parent']) if s['parent'] else None
            d=verify_checkpoint(model_path(out,seed,s['name']).parent,s['steps'],sha(parent) if parent else None)
            rows.append(dict(seed=seed,stage=s['name'],**d))
    write(Path(out)/'training_audit.json',rows);return rows

def runtime(out,seed,spec,grid,physics):
    import gymnasium as gym
    from .study_probe import load,Probe
    from .unified_policy import actor
    from .contact_env import ENVIRONMENT_IDS
    from .hover import HoverWindow
    from .study_hover_factorial import Combined
    policy=actor(load(model_path(out,seed,spec['name'])))
    if spec['kind'] in ('window','landing'):
        env=Probe('D0',actor(load(model_path(out,seed,'06_attitude'))),actor(load(model_path(out,seed,'07_window'))),grid=grid)
        if spec['kind']=='window':policy=actor(load(model_path(out,seed,'08_landing')))
        return env,policy
    six=spec['arm'] in ('six','both');w,t=grid
    env=gym.make(ENVIRONMENT_IDS[physics],continuous=six,enable_wind=bool(w or t),wind_power=w,turbulence_power=t)
    if six:env=Combined(env)
    if spec['kind'] in ('hover','attitude'):env=HoverWindow(env,window_steps=20 if spec['arm'] in ('long','angle','six','both') else 10)
    return env,policy

def evaluate_job(job):
    import numpy as np,pandas as pd,torch
    from .landing import landing_state
    from .friction_diagnostics import contact_sample
    out,seed,spec,grid,physics=job;p=verify(out);torch.set_num_threads(1)
    w,t=grid;path=Path(out)/'evaluation_chunks'/f'{seed}_{spec["name"]}_{w}_{t}_{physics}.csv'
    if path.exists():return
    bank=p['banks']['test'];env,policy=runtime(out,seed,spec,grid,physics);rows=[]
    try:
        for ep in range(bank['start'],bank['start']+bank['count']):
            obs,_=env.reset(seed=ep);initial=__import__('lunarlander.unified_benchmark',fromlist=['initial_fingerprint']).initial_fingerprint(env,obs)
            first=None;fuel=0
            for step in range(1,1001):
                a=policy(obs);before=obs.copy();obs,r,term,trunc,info=env.step(a)
                fuel+=.3*(a in (2,4,5))+.03*(a in (1,3,4,5))
                pts=contact_sample(env.unwrapped)['points']
                if first is None and pts:
                    raw=env.unwrapped;first=dict(first_pad=int(all(raw.helipad_x1<=x<=raw.helipad_x2 for x,y in pts)),first_vx=float(before[2]),first_vy=float(before[3]),first_angle=float(before[4]),first_omega=float(before[5]))
                if term or trunc:break
            state=landing_state(env.unwrapped,obs,term,trunc)
            if spec['kind']=='landing':fuel=env.combo_fuel
            rows.append(dict(model=seed,version=spec['name'],wind=w,turb=t,physics=physics,seed=ep,initial_hash=initial,success=int(state['physical_pad_success']),timeout=int(trunc and not term),steps=step,fuel=fuel,**(first or {})))
    finally:env.close()
    path.parent.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'),index=False);path.with_suffix('.tmp').replace(path)

def evaluate(out,workers):
    import pandas as pd
    p=verify(out);audit(out)
    from .unified_inference import audit_inference
    audit_inference(out)
    # Window alone is an internal model. D0 is the evaluated composite policy.
    specs=[s for s in p['stages'] if s['kind']!='window']
    jobs=[(str(out),seed,s,g,physics) for seed in p['training_seeds'] for s in specs for g in p['grid'] for physics in (['friction-v1'] if s['kind']=='landing' else ['contact-v1','friction-v1'])]
    with ProcessPoolExecutor(workers) as pool:
        for i,_ in enumerate(pool.map(evaluate_job,jobs),1):
            if i%20==0:print(f'EVALUATE {i}/{len(jobs)}',flush=True)
    paths=[Path(out)/'evaluation_chunks'/f'{seed}_{s["name"]}_{g[0]}_{g[1]}_{physics}.csv' for _,seed,s,g,physics in jobs]
    df=pd.concat([pd.read_csv(f) for f in paths],ignore_index=True)
    keys=['model','version','wind','turb','physics','seed']
    expected={(seed,s['name'],*g,physics,ep) for _,seed,s,g,physics in jobs for ep in range(p['banks']['test']['start'],p['banks']['test']['start']+p['banks']['test']['count'])}
    if df.duplicated(keys).any() or set(df[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Incomplete evaluation')
    if not df.success.isin([0,1]).all():raise ValueError('Invalid outcomes')
    if df.groupby(['model','wind','turb','seed']).initial_hash.nunique().max()!=1:raise ValueError('Initial states differ')
    df.to_csv(Path(out)/'episodes.csv',index=False)
    df.groupby(['version','physics']).agg(success_rate=('success','mean'),n=('success','size'),timeout=('timeout','mean'),fuel=('fuel','mean')).to_csv(Path(out)/'summary.csv')
    paired_report(out,df,p)
    write(Path(out)/'evaluation_completed.json',dict(episodes=len(df),sha256=sha(Path(out)/'episodes.csv')))

def paired_report(out,df,p):
    import numpy as np,pandas as pd
    rows=[];rng=np.random.default_rng(p['bootstrap']['seed'])
    for cand,base in PAIRS:
        for physics in ['contact-v1','friction-v1']:
            a=df[(df.version==cand)&(df.physics==physics)];b=df[(df.version==base)&(df.physics==physics)]
            if a.empty or b.empty:continue
            keys=['model','wind','turb','seed'];j=a.merge(b,on=keys,suffixes=('_a','_b'),validate='one_to_one')
            if len(j)!=len(a) or len(j)!=len(b):raise ValueError('Missing matched outcomes')
            j['delta']=j.success_a-j.success_b
            mat=j.pivot(index='model',columns=['seed','wind','turb'],values='delta').to_numpy().reshape(len(p['training_seeds']),p['banks']['test']['count'],len(p['grid']))
            mat=mat.mean(axis=2);draws=[]
            for _ in range(p['bootstrap']['draws']):draws.append(mat[rng.integers(mat.shape[0],size=mat.shape[0])][:,rng.integers(mat.shape[1],size=mat.shape[1])].mean()*100)
            alpha=.05/len(PAIRS);lo,hi=np.quantile(draws,[alpha/2,1-alpha/2])
            rows.append(dict(candidate=cand,baseline=base,physics=physics,delta_pp=j.delta.mean()*100,lower=lo,upper=hi,ci_level=1-alpha,n=len(j),recovered=int((j.delta==1).sum()),regressed=int((j.delta==-1).sum()),positive_models=int((mat.mean(axis=1)>0).sum())))
    pd.DataFrame(rows).to_csv(Path(out)/'paired_comparisons.csv',index=False)

def main():
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['init','train','evaluate','audit','all']);a.add_argument('--output',type=Path,required=True);a.add_argument('--smoke',action='store_true');a.add_argument('--workers',type=int,default=3);args=a.parse_args()
    out=args.output.resolve()
    if args.workers<1:a.error('workers must be positive')
    if args.phase=='init':print(init(out,args.smoke));return
    if args.phase=='all' and not out.exists():init(out,args.smoke)
    p=verify(out)
    if args.phase in ('train','all'):
        with ProcessPoolExecutor(args.workers) as pool:list(pool.map(train_seed,[(str(out),s) for s in p['training_seeds']]))
        audit(out)
    if args.phase in ('evaluate','all'):evaluate(out,args.workers)
    if args.phase=='audit':print(audit(out))
    if args.phase=='all':
        from . import unified_controls
        unified_controls.run(out,args.workers)
    print('COMPLETE '+args.phase,flush=True)

if __name__=='__main__':main()
