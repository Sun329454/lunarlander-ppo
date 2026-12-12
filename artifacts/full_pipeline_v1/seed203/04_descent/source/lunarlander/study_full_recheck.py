"""Recheck previously unadopted inference controls after full retraining.

Fixed legacy candidate parameters, new validation and test environments, no
selection on the final test. This study does not overwrite prior decisions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import pandas as pd
import torch

from .landing_finish import FinishConfig, LandingFinish
from .landing import landing_state
from .rewards import pad_bounds_normalized
from .study_full_pipeline import (read,write,verify_sources,audit_training,runtime,sha,
                                  replay as core_replay,local_path)
from .provenance import record_provenance
from .paths import ROOT


def configs():
    return {
        'baseline':FinishConfig(),
        'predict':FinishConfig(lookahead=.08),
        'settle':FinishConfig(settle=True,speed=.05,omega=.06,angle=.26),
        'combined':FinishConfig(lookahead=.08,settle=True,speed=.05,omega=.06,angle=.26),
    }


def initialize(out,study,smoke=False):
    out=Path(out).resolve();study=Path(study).resolve();base=verify_sources(study)
    if bool(smoke)!=bool(base['smoke']):raise ValueError('Smoke scope must match the full study')
    out.mkdir(parents=True,exist_ok=False)
    p=dict(version='full-pipeline-recheck-v1',smoke=smoke,study=local_path(study),
        base_protocol_sha=sha(study/'protocol.json'),models=base['training_seeds'],compensation=base['compensation'],
        candidates={k:v.to_dict() for k,v in configs().items()},grid=base['final_test']['grid'],
        validation=dict(start=735000,count=2 if smoke else 20),test=dict(start=740000,count=2 if smoke else 100),
        selection='Parameters fixed from previous experiment. Validation only determines guard eligibility; never tune or choose parameters on final test.',
        eligibility='Each candidate must keep nominal and 20/2 within 3pp of baseline and timeout rise within 3pp on validation.',
        adoption=dict(priority=['combined','settle','predict'],minimum_gain_pp=1.,positive_seeds_min=1 if smoke else 3,
                      family_comparisons=3,bootstrap_draws=20000,adjusted_ci_percent=98.33333333333333,
                      nominal_drop_limit_pp=1.,strong_drop_limit_pp=3.,timeout_rise_limit_pp=1.),
        interpretation='New complete-pipeline models plus independently refitted per-seed observers; reassesses conditional usefulness. Does not retrospectively label earlier results effective.',
        excluded='Longer hover and six-action policies require matched extra training; they are not inference toggles and are not tested here.',
        demo=dict(model=base['training_seeds'][0],seed=740000,grid=[20,2]))
    write(out/'protocol.json',p)
    record_provenance(out,sources=[Path(__file__),ROOT/'lunarlander/landing_finish.py'])
    return p


def verify(out):
    out=Path(out);p=read(out/'protocol.json');study=ROOT/p['study']
    if sha(study/'protocol.json')!=p['base_protocol_sha']:raise ValueError('Full pipeline protocol changed')
    verify_sources(study)
    for name,digest in read(out/'provenance.json')['source_sha256'].items():
        if sha(ROOT/name)!=digest or sha(out/'source'/name)!=digest:raise ValueError('Recheck source changed')
    return p,study


def replay(env,policy,calibration,base_config,config,seed,on_step=None):
    obs,_=env.reset(seed=seed)
    ctrl=LandingFinish(calibration,base_config,config,pad_bounds_normalized(env.unwrapped))
    first_step=None;settle_steps=0;changed=0
    for step in range(1,1001):
        active=env.phase==2;nominal=policy(obs) if active else 0
        action=ctrl.command(obs,policy,active=active) if active else 0
        changed+=int(action!=nominal);settle_steps+=int(ctrl.mode=='settle')
        nxt,reward,term,trunc,_=env.step(action)
        ctrl.update(obs,action,nxt,active=active,terminated=term,truncated=trunc)
        if any(nxt[6:8]) and first_step is None:first_step=step
        obs=nxt
        if on_step:on_step(env,obs,step,action,reward,term,trunc)
        if term or trunc:break
    state=landing_state(env.unwrapped,obs,term,trunc)
    return dict(success=int(state['physical_pad_success']),timeout=int(trunc and not term),steps=step,fuel=env.combo_fuel,
                first_step=first_step,settle_steps=settle_steps,gate_entries=ctrl.gate.entries,gate_releases=ctrl.gate.releases,changed=changed)


def one(job):
    out,phase,model,arm,w,t=job;out=Path(out);p=read(out/'protocol.json');study=ROOT/p['study'];torch.set_num_threads(1)
    name=f'{model}_{arm}_{w}_{t}.csv';path=out/f'{phase}_chunks'/name
    if path.exists():return name
    env,policy,cal=runtime(study,'full',model,(w,t));rows=[]
    try:
        for seed in range(p[phase]['start'],p[phase]['start']+p[phase]['count']):
            r=replay(env,policy,cal,p['compensation'],FinishConfig(**p['candidates'][arm]),seed)
            # The baseline must be exactly the adopted force-only controller.
            if arm=='baseline' and seed==p[phase]['start']:
                check=core_replay(env,policy,cal,p['compensation'],'force_only',seed)
                for k in ('success','timeout','fuel','steps','first_step'):
                    if r[k]!=check[k]:raise ValueError(f'Baseline identity failed: {model} {w}/{t} {k}')
            rows.append(dict(model=model,arm=arm,wind=w,turb=t,seed=seed,**r))
    finally:env.close()
    pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'),index=False);path.with_suffix('.tmp').replace(path)
    return name


def evaluate(out,phase,workers):
    out=Path(out);p,study=verify(out);audit=audit_training(study,calibrated=True)
    lock=dict(protocol_sha=sha(out/'protocol.json'),pipeline=audit)
    if phase=='test':
        selected=read(out/'selected.json')
        if selected['validation_sha']!=sha(out/'validation.csv') or selected['protocol_sha']!=lock['protocol_sha']:
            raise ValueError('Validation or selection changed before test')
        lock['selection_sha']=sha(out/'selected.json')
    lockfile=out/f'{phase}_lock.json'
    if lockfile.exists():
        if read(lockfile)!=lock:raise ValueError('Frozen recheck inputs changed')
    else:write(lockfile,lock)
    (out/f'{phase}_chunks').mkdir(exist_ok=True)
    jobs=[(str(out),phase,model,arm,w,t) for model,arm,(w,t) in product(p['models'],p['candidates'],p['grid'])]
    with ProcessPoolExecutor(workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(one,j) for j in jobs]),1):
            f.result()
            if i%30==0 or i==len(jobs):print(f'{phase}: {i}/{len(jobs)} groups',flush=True)
    df=pd.concat([pd.read_csv(out/f'{phase}_chunks'/f'{m}_{a}_{w}_{t}.csv') for _,_,m,a,w,t in jobs],ignore_index=True)
    keys=['model','arm','wind','turb','seed']
    expected={(m,a,w,t,s) for _,_,m,a,w,t in jobs for s in range(p[phase]['start'],p[phase]['start']+p[phase]['count'])}
    if df.duplicated(keys).any() or set(df[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Incomplete recheck matrix')
    df.sort_values(keys).to_csv(out/f'{phase}.csv',index=False)
    if phase=='validation':
        nominal=df.query('wind==0 and turb==0').groupby('arm').success.mean()
        strong=df.query('wind==20 and turb==2').groupby('arm').success.mean()
        timeout=df.groupby('arm').timeout.mean()
        eligible=[a for a in p['candidates'] if nominal[a]>=nominal['baseline']-.030000001 and
                  strong[a]>=strong['baseline']-.030000001 and timeout[a]<=timeout['baseline']+.030000001]
        write(out/'selected.json',dict(eligible=eligible,parameters=p['candidates'],
              protocol_sha=sha(out/'protocol.json'),validation_sha=sha(out/'validation.csv')))
    write(out/f'{phase}_completed.json',dict(episodes=len(df),sha256=sha(out/f'{phase}.csv'),complete_pairing=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['init','validation','test'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--study',type=Path)
    p.add_argument('--workers',type=int,default=5);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    if a.phase=='init':
        if a.study is None:p.error('--study required')
        initialize(a.output,a.study,a.smoke)
    else:evaluate(a.output,a.phase,a.workers)


if __name__=='__main__':main()
