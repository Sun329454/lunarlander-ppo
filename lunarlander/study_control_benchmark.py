"""Paired control comparison on the existing five complete-pipeline models."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
from itertools import product
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .axis_adaptive import AxisCompensator, AxisConfig
from .friction_diagnostics import contact_sample
from .landing import landing_state
from .landing_finish import FinishConfig, SettleGate, predict_observation
from .paths import ROOT
from .provenance import record_provenance
from .rewards import pad_bounds_normalized
from .study_neural_fly import Adaptive, inputs, HORIZON
from .study_probe import Probe, WINDOW_MASK, actor, load, sha, wind_label
from .study_full_pipeline import (read, write, verify_sources, audit_training, stage_model,
                                  runtime as full_runtime, local_path)


UPSTREAM = 'third_party/neural_fly_0ed5024/mlmodel.py'
UPSTREAM_SHA = 'cc927bfcb2568b441e1d64860b6b20591e5854788e8126d42f512eb58931146a'


def control_specs():
    return {
        'nf_constant': dict(method='constant',settle=False,lookahead=0.),
        'nf_prediction': dict(method='prediction',settle=False,lookahead=0.),
        'nf_composite': dict(method='composite',settle=False,lookahead=0.),
        'ema_dual': dict(method='ema_dual',settle=False,lookahead=0.),
        'ema_force': dict(method='ema_force',settle=False,lookahead=0.),
        'force_predict': dict(method='ema_force',settle=False,lookahead=.08),
        'force_settle': dict(method='ema_force',settle=True,lookahead=0.),
        'force_combined': dict(method='ema_force',settle=True,lookahead=.08),
        'none_settle': dict(method='none',settle=True,lookahead=0.),
        'nf_settle': dict(method='composite',settle=True,lookahead=0.),
    }


def initialize(out, smoke=False):
    out=Path(out).resolve();study=ROOT/'artifacts/full_pipeline_v1'
    original=verify_sources(study);training=audit_training(study,calibrated=True)
    if sha(ROOT/UPSTREAM)!=UPSTREAM_SHA:raise ValueError('Pinned official source changed')
    out.mkdir(parents=True,exist_ok=False)
    base=dict(version='control-benchmark-v3',smoke=smoke,study=local_path(study),
        source_protocol_sha=sha(study/'protocol.json'),
        training_seeds=[201] if smoke else original['training_seeds'],
        training='Reuse the exact existing complete-pipeline PPO weights 201-205; NO PPO retraining or seed replacement.',
        grid=[[0,0],[20,2]] if smoke else original['final_test']['grid'],
        representation=dict(start=899100 if smoke else 821000,count=2 if smoke else 12,epochs=2 if smoke else 18,
                            per_seed=False,fit_seed=907,gains=[.5,1.,2.],
                            numerical_solve='Same ridge objective lambda=.02, solved by augmented float64 QR. Original float32 normal equations were singular on the pooled data. Corrected before validation/test; no hyperparameter or objective change.'),
        controller_validation=dict(start=899200 if smoke else 826000,count=2 if smoke else 20),
        test=dict(start=899300 if smoke else 840000,count=2 if smoke else 100),
        compensation=original['compensation'],
        physics='friction-v1; terrain and leg friction 2; natural termination only',
        success='Natural stable termination, no crash/out of bounds, center inside physical pad, both actual ground contacts. Timeout is failure.',
        scope='Only online compensation and pre/post-contact control; no historical reward/wind/hover retraining and no observation-noise tests.',
        calibration='Reuse the SAME original per-seed residual calibration for every compensation method. Refit ONE shared original Neural-Fly basis on pooled trajectories of all five existing models, as in the original method; do not transfer the old 3-model basis.',
        test_rule='One untouched final environment bank shared by all arms, with identical terrain/initial state/wind phase. No final-test tuning or model filtering.')
    write(out/'protocol.json',base);write(out/'model_lock.json',training)
    p=dict(study_protocol_sha=sha(out/'protocol.json'),controls=control_specs(),evaluated_stages=['D0'],
        finish=dict(speed=.05,omega=.06,angle=.26,dwell=5,margin=.02),
        upstream=dict(repository='https://github.com/aerorobotics/neural-fly',commit='0ed50246b1f1db194e8f0726749351636d3501bf',file=UPSTREAM,sha256=UPSTREAM_SHA),
        neural_fit='Original Phi_Net/H_Net_CrossEntropy; unchanged support/query, adversarial objective and 18 epochs. One shared representation fitted to pooled five-model trajectories, preserving the original training design and initialization seed 907. Existing per-model residual calibrations are shared with EMA.',
        gain_selection='Global composite validation mean across all five models and 15 winds; gains .5/1/2; smaller wins ties. This selected gain applies to all original NF arms. EMA settings are fixed.',
        primary_comparisons=[['nf_composite','D0'],['ema_dual','nf_composite'],['ema_force','ema_dual'],['force_settle','ema_force']],
        primary_ci='Bonferroni 4 comparisons: 98.75% paired crossed model/environment bootstrap; 20000 draws, fixed 15-wind grid.',
        interpretation='All arms share exactly the same five existing PPO pipelines and the same seed-local residual calibrations. No automatic deployment change.',smoke=smoke)
    write(out/'control_protocol.json',p);folder=out/'control_source';folder.mkdir()
    record_provenance(folder,sources=[Path(__file__),ROOT/UPSTREAM])
    return p

def verify(out):
    out=Path(out);base=read(out/'protocol.json');p=read(out/'control_protocol.json');study=ROOT/base['study']
    verify_sources(study)
    if sha(study/'protocol.json')!=base['source_protocol_sha'] or p['study_protocol_sha']!=sha(out/'protocol.json'):
        raise ValueError('Frozen protocol changed')
    for name,digest in read(out/'control_source/provenance.json')['source_sha256'].items():
        if sha(ROOT/name)!=digest or sha(out/'control_source/source'/name)!=digest:raise ValueError(f'Control source changed: {name}')
    return base,p


def audit(out):
    out=Path(out);base,p=verify(out)
    original=audit_training(ROOT/base['study'],calibrated=True)
    if original!=read(out/'model_lock.json'):raise ValueError('Existing five models or calibrations changed')
    return dict(training_seeds=base['training_seeds'],pipeline=original)


def checkpoint(out,seed,name):
    base=read(Path(out)/'protocol.json');names={'uniform_attitude':'06_attitude','window':'07_window','D0':'08_landing'}
    return stage_model(ROOT/base['study'],seed,names[name])

def runtime(out,seed,arm,grid):
    base=read(Path(out)/'protocol.json')
    env,policy,cal=full_runtime(ROOT/base['study'],'full',seed,grid)
    return env,policy

def calibration(out,seed):
    base=read(Path(out)/'protocol.json')
    return dict(np.load(ROOT/base['study']/f'seed{seed}'/'calibration/estimator.npz'))

def fit_seed(job):
    out,seed=job;out=Path(out);base,p=verify(out);torch.set_num_threads(1)
    folder=out/f'seed{seed}'/'neural_basis'
    if (folder/'collected.json').exists():
        if sha(folder/'training_data.npz')!=read(folder/'collected.json')['data_sha']:raise ValueError('Dataset changed')
        return seed
    folder.mkdir(parents=True)
    X=[];Y=[];D=[];coverage=[];c=base['representation'];started=time.time()
    for domain,grid in enumerate(base['grid']):
        env,policy=runtime(out,seed,'D0',grid)
        try:
            for ep in range(c['start'],c['start']+c['count']):
                o,_=env.reset(seed=ep);xs=[];ys=[];n=0
                while True:
                    phase=env.phase;a=policy(o) if phase==2 else 0
                    truth=wind_label(env.unwrapped);after,_,term,trunc,_=env.step(a)
                    if phase==2 and not(term or trunc or any(after[6:8])):
                        xs.append(inputs(o,a));ys.append(truth)
                        if len(xs)==HORIZON:
                            X.append(xs);Y.append(ys);D.append(domain);n+=1;xs=[];ys=[]
                    o=after
                    if term or trunc or any(o[6:8]):break
                coverage.append(dict(model=seed,seed=ep,wind=grid[0],turb=grid[1],segments=n))
        finally:env.close()
    if not X:raise ValueError('No complete representation segments')
    np.savez_compressed(folder/'training_data.npz',X=np.asarray(X),Y=np.asarray(Y),D=np.asarray(D))
    pd.DataFrame(coverage).to_csv(folder/'coverage.csv',index=False)
    write(folder/'collected.json',dict(data_sha=sha(folder/'training_data.npz'),segments=len(D),
        parents={name:sha(checkpoint(out,seed,name)) for name in ('uniform_attitude','window','D0')},
        source='Fresh existing-model trajectories; no PPO retraining'))
    print(f'DATA COMPLETE seed={seed} segments={len(D)}',flush=True)
    return seed


def reuse_data(out,source):
    import shutil
    out=Path(out);source=Path(source);base,p=verify(out);prior=read(source/'protocol.json')
    for key in ('training_seeds','grid','study','source_protocol_sha'):
        if base[key]!=prior[key]:raise ValueError('Representation data cohort mismatch')
    for key in ('start','count'):
        if base['representation'][key]!=prior['representation'][key]:raise ValueError('Representation data seeds mismatch')
    for seed in base['training_seeds']:
        old=source/f'seed{seed}'/'neural_basis';meta=read(old/'completed.json')
        if sha(old/'training_data.npz')!=meta['data_sha']:raise ValueError('Dataset changed')
        for n,h in meta['parents'].items():
            if sha(checkpoint(out,seed,n))!=h:raise ValueError('Data parent changed')
        folder=out/f'seed{seed}'/'neural_basis';folder.mkdir(parents=True,exist_ok=False)
        for name in ('training_data.npz','coverage.csv'):shutil.copyfile(old/name,folder/name)
        write(folder/'collected.json',dict(data_sha=meta['data_sha'],segments=meta['segments'],parents=meta['parents'],
             source=local_path(old/'training_data.npz'),note='Reuse only trajectories collected before validation/test; discard the independently fitted per-model network.'))


def fit_shared(out):
    out=Path(out);base,p=verify(out);torch.set_num_threads(1);c=base['representation']
    folder=out/'shared_basis';folder.mkdir(exist_ok=False);started=time.time()
    batches=[dict(np.load(out/f'seed{seed}'/'neural_basis/training_data.npz')) for seed in base['training_seeds']]
    X,Y,D=[np.concatenate([batch[key] for batch in batches]) for key in ('X','Y','D')]
    spec=importlib.util.spec_from_file_location('pinned_neural_fly',ROOT/UPSTREAM)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    torch.set_default_dtype(torch.float32);torch.manual_seed(c['fit_seed'])
    X=torch.tensor(X,dtype=torch.float32);Y=torch.tensor(Y,dtype=torch.float32)/torch.tensor([20.,2.])
    D=torch.tensor(D,dtype=torch.long)
    options=dict(dim_x=10,dim_a=4,num_c=len(base['grid']))
    phi=module.Phi_Net(options).float();adv=module.H_Net_CrossEntropy(options).float()
    opt=torch.optim.Adam(phi.parameters(),lr=.002);cls=torch.optim.Adam(adv.parameters(),lr=.002);history=[]
    for epoch in range(c['epochs']):
        losses=[]
        for ids in torch.randperm(len(D)).split(128):
            z=phi(X[ids].reshape(-1,10)).reshape(len(ids),HORIZON,4)
            support=z[:,::2];target=Y[ids,::2]
            coef=ridge_coefficients(support,target)
            pred=z[:,1::2].double()@coef;summary=z.mean(dim=1)
            cls.zero_grad();nn.functional.cross_entropy(adv(summary.detach()),D[ids]).backward();cls.step()
            loss=(pred-Y[ids,1::2]).square().mean()-.01*nn.functional.cross_entropy(adv(summary),D[ids])
            if not torch.isfinite(loss):raise ValueError(f'Nonfinite representation loss at epoch {epoch+1}')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(phi.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),max_basis=float(z.detach().abs().max())))
        pd.DataFrame(history).to_csv(folder/'loss.csv',index=False)
    weights={k:v.detach().numpy() for k,v in phi.state_dict().items()}
    np.savez(folder/'basis.npz',**weights);pd.DataFrame(history).to_csv(folder/'loss.csv',index=False)
    write(folder/'completed.json',dict(basis_sha=sha(folder/'basis.npz'),segments=len(D),fit_seed=c['fit_seed'],
        epochs=c['epochs'],elapsed_seconds=time.time()-started,upstream_sha=UPSTREAM_SHA,
        data_hashes={str(seed):sha(out/f'seed{seed}'/'neural_basis/training_data.npz') for seed in base['training_seeds']},
        training_design='One shared original representation fitted on all five PPO models, as in study_neural_fly.fit'))
    print(f'SHARED BASIS COMPLETE segments={len(D)}',flush=True)


def ridge_coefficients(support,target):
    """Original ridge=.02 objective, without squaring the condition number.

    Solve min ||A C - Y||^2 + .02 ||C||^2 via float64 augmented QR.
    The float32 normal-equation version loses its small diagonal ridge when
    learned basis columns become large/collinear. No feature clipping or new
    regularization is introduced; gradients still flow to the representation.
    """
    a=support.double();b=target.double();batch=a.shape[0];dim=a.shape[-1]
    regularizer=(.02**.5)*torch.eye(dim,dtype=torch.float64,device=a.device).expand(batch,-1,-1)
    augmented=torch.cat((a,regularizer),dim=1)
    response=torch.cat((b,torch.zeros((batch,dim,b.shape[-1]),dtype=torch.float64,device=b.device)),dim=1)
    q,r=torch.linalg.qr(augmented,mode='reduced')
    return torch.linalg.solve_triangular(r,q.transpose(-1,-2)@response,upper=True)

def initial_fingerprint(env,obs):
    raw=env.unwrapped
    # Initial state, terrain and wind phase must match across EVERY algorithm.
    vertices=[tuple(float(v) for v in vertex) for fixture in raw.moon.fixtures for vertex in fixture.shape.vertices]
    value=dict(state=np.asarray(obs[:8]).tolist(),terrain=vertices,
               wind_idx=int(getattr(raw,'wind_idx',0)),torque_idx=int(getattr(raw,'torque_idx',0)))
    import json
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def replay(env,policy,cal,basis,base_config,spec,finish_params,seed,gain=1.,on_step=None):
    obs,_=env.reset(seed=seed);initial=initial_fingerprint(env,obs)
    method=spec.get('method','none');ctrl=None
    if method in ('constant','prediction','composite'):ctrl=Adaptive(method,gain,basis,cal)
    elif method in ('ema_dual','ema_force'):ctrl=AxisCompensator(cal,base_config,AxisConfig(torque_gain=0. if method=='ema_force' else 1.))
    cfg=FinishConfig(settle=spec.get('settle',False),lookahead=spec.get('lookahead',0.),**finish_params)
    gate=SettleGate(cfg,pad_bounds_normalized(env.unwrapped))
    contacted=False;fuel=0.;changed=0;first=None;first_pad=None;first_values=[None]*4
    post_peak_angle=post_peak_omega=0.;post_air=0;settle_steps=0
    for step in range(1,1001):
        phase=env.phase if isinstance(env,Probe) else 2;active=phase==2
        nominal=policy(obs) if active else 0;action=nominal
        airborne=active and not contacted
        if airborne and ctrl is not None:
            if isinstance(ctrl,AxisCompensator):
                corrected=ctrl.observation(obs)
                corrected=predict_observation(corrected,obs,cfg.lookahead)
                action=policy(corrected)
            else:action=ctrl.command(obs,policy)
        if active and gate.command_off(obs):action=0;settle_steps+=1
        changed+=int(action!=nominal)
        executed=env.prefix(obs[:10]) if phase==0 else env.window(obs*WINDOW_MASK) if phase==1 else action
        nxt,reward,term,trunc,_=env.step(action)
        fuel+=.3*(executed in (2,4,5))+.03*(executed in (1,3,4,5))
        touching=bool(any(nxt[6:8]))
        if airborne and ctrl is not None:
            if isinstance(ctrl,AxisCompensator):ctrl.update(obs,action,nxt,terminated=term,truncated=trunc)
            elif not(touching or term or trunc):ctrl.update(obs,action,nxt)
        if touching and first is None:
            first=step;first_values=[float(obs[i]) for i in (2,3,4,5)]
            raw=env.unwrapped;points=contact_sample(raw)['points']
            first_pad=int(bool(points) and all(raw.helipad_x1<=p[0]<=raw.helipad_x2 for p in points))
        contacted|=touching
        if contacted:
            post_peak_angle=max(post_peak_angle,abs(float(nxt[4])))
            post_peak_omega=max(post_peak_omega,abs(float(nxt[5])))
            post_air+=int(not touching)
        obs=nxt
        if on_step:on_step(env,obs,step,executed,reward,term,trunc)
        if term or trunc:break
    state=landing_state(env.unwrapped,obs,term,trunc)
    return dict(success=int(state['physical_pad_success']),timeout=int(trunc and not term),
        crashed=state['crashed'],out_of_bounds=state['out_of_bounds'],off_pad=int(state['success'] and not state['physical_pad_success']),
        steps=step,fuel=fuel,changed=changed,first_step=first,first_pad=first_pad,
        first_vx=first_values[0],first_vy=first_values[1],first_angle=first_values[2],first_omega=first_values[3],
        post_peak_angle=post_peak_angle,post_peak_omega=post_peak_omega,post_air_steps=post_air,
        settle_steps=settle_steps,gate_entries=gate.entries,gate_releases=gate.releases,initial_hash=initial)


def one(job):
    out,phase,model,arm,w,t,gain=job;out=Path(out);base=read(out/'protocol.json');p=read(out/'control_protocol.json')
    torch.set_num_threads(1)
    name=f'{model}_{arm}_{w}_{t}_{gain:g}.csv';path=out/f'{phase}_chunks'/name
    if path.exists():return name
    env,policy=runtime(out,model,arm,(w,t));cal=calibration(out,model)
    basis=dict(np.load(out/'shared_basis/basis.npz'))
    spec=p['controls'].get(arm,dict(method='none'));rows=[]
    bank=base['controller_validation'] if phase=='validation' else base['test']
    try:
        for seed in range(bank['start'],bank['start']+bank['count']):
            result=replay(env,policy,cal,basis,base['compensation'],spec,p['finish'],seed,gain)
            rows.append(dict(model=model,arm=arm,wind=w,turb=t,seed=seed,gain=gain,**result))
    finally:env.close()
    pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'),index=False);path.with_suffix('.tmp').replace(path)
    return name


def input_lock(out):
    result=audit(out);out=Path(out);datasets={}
    for seed in result['training_seeds']:
        folder=out/f'seed{seed}'/'neural_basis';done=read(folder/'collected.json')
        if sha(folder/'training_data.npz')!=done['data_sha']:raise ValueError('Changed representation data')
        for n,h in done['parents'].items():
            if sha(checkpoint(out,seed,n))!=h:raise ValueError('Changed data parent')
        datasets[str(seed)]=done
    shared=read(out/'shared_basis/completed.json')
    if sha(out/'shared_basis/basis.npz')!=shared['basis_sha']:raise ValueError('Shared basis changed')
    if shared['data_hashes']!={s:d['data_sha'] for s,d in datasets.items()}:raise ValueError('Shared basis training data changed')
    return dict(training=result,datasets=datasets,shared_basis=shared,control_protocol_sha=sha(out/'control_protocol.json'))

def evaluate(out,phase,workers):
    out=Path(out);base,p=verify(out);lock=input_lock(out)
    if phase=='validation':arms=['nf_composite'];gains=base['representation']['gains']
    else:
        selected=read(out/'selected_gain.json')
        if selected['validation_sha']!=sha(out/'validation.csv'):raise ValueError('Validation changed')
        lock['selected_gain_sha']=sha(out/'selected_gain.json')
        arms=p['evaluated_stages']+list(p['controls']);gains=[selected['gain']]
    lockfile=out/f'{phase}_lock.json'
    if lockfile.exists():
        if read(lockfile)!=lock:raise ValueError('Frozen inputs changed')
    else:write(lockfile,lock)
    (out/f'{phase}_chunks').mkdir(exist_ok=True)
    jobs=[(str(out),phase,m,a,w,t,g) for m,a,(w,t),g in product(base['training_seeds'],arms,base['grid'],gains)]
    with ProcessPoolExecutor(workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(one,j) for j in jobs]),1):
            f.result()
            if i%25==0 or i==len(jobs):print(f'{phase.upper()} {i}/{len(jobs)} groups',flush=True)
    data=pd.concat([pd.read_csv(out/f'{phase}_chunks'/f'{m}_{a}_{w}_{t}_{g:g}.csv') for _,_,m,a,w,t,g in jobs],ignore_index=True)
    bank=base['controller_validation'] if phase=='validation' else base['test']
    keys=['model','arm','wind','turb','gain','seed']
    expected={(m,a,w,t,g,s) for _,_,m,a,w,t,g in jobs for s in range(bank['start'],bank['start']+bank['count'])}
    if data.duplicated(keys).any() or set(data[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Incomplete paired matrix')
    if not data.success.isin([0,1]).all() or ((data.success+data.timeout)>1).any():raise ValueError('Invalid outcome')
    if data.groupby(['wind','turb','seed']).initial_hash.nunique().max()!=1:raise ValueError('Initial state/terrain/wind mismatch')
    data.sort_values(keys).to_csv(out/f'{phase}.csv',index=False)
    if phase=='validation':
        means=data.groupby('gain').success.mean().sort_index();best=float(means.idxmax())
        write(out/'selected_gain.json',dict(gain=best,validation_sha=sha(out/'validation.csv'),means=means.to_dict(),
            rule=p['gain_selection'],protocol_sha=sha(out/'control_protocol.json')))
    write(out/f'{phase}_completed.json',dict(episodes=len(data),sha256=sha(out/f'{phase}.csv'),lock_sha=sha(lockfile),
        complete_pairing=True,identical_initial_states=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['init','fit','validation','test'])
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=5);parser.add_argument('--smoke',action='store_true');parser.add_argument('--reuse-data',type=Path)
    a=parser.parse_args()
    if a.phase=='init':print(initialize(a.output,a.smoke));return
    if a.phase=='fit':
        base,p=verify(a.output);audit(a.output)
        if a.reuse_data:reuse_data(a.output,a.reuse_data)
        else:
            with ProcessPoolExecutor(a.workers) as pool:
                for seed in pool.map(fit_seed,[(str(a.output.resolve()),s) for s in base['training_seeds']]):print(f'DATA DONE {seed}',flush=True)
        fit_shared(a.output)
    else:evaluate(a.output,a.phase,a.workers)


if __name__=='__main__':main()
