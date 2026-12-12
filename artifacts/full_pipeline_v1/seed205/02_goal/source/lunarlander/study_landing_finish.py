"""Validate two finish-control mechanisms, then lock a four-arm paired test."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from .contact_env import FRICTION_ENV_ID
from .friction_diagnostics import contact_sample
from .landing import landing_state
from .landing_finish import FinishConfig,LandingFinish
from .paths import ROOT
from .provenance import record_provenance
from .rewards import pad_bounds_normalized
from .study_adaptive import PRIOR,model_path
from .study_axis_adaptive import verify as verify_axis
from .study_probe import GRID,SEEDS,Probe,actor,components,load,sha

AXIS=ROOT/'artifacts/axis_adaptive_v1'


def candidates():
    return [dict(name='baseline',config=FinishConfig().to_dict())]+[
        dict(name=f'predict_{h:g}',config=FinishConfig(lookahead=h).to_dict()) for h in (.04,.08,.12)]+[
        dict(name='settle_strict',config=FinishConfig(settle=True).to_dict()),
        dict(name='settle_relaxed',config=FinishConfig(settle=True,speed=.05,omega=.06,angle=.26).to_dict())]


def run(job):
    cohort,model,spec,base_config,start,count,grids=job
    torch.set_num_threads(1)
    policy=actor(load(model_path(cohort,model)))
    args=components(model) if cohort=='historical' else None
    calibration=dict(np.load(PRIOR/'estimator.npz'));rows=[]
    for wind,turb in grids:
        env=(Probe('D0',*args,grid=(wind,turb),telemetry=True) if args else
             gym.make(FRICTION_ENV_ID,continuous=False,enable_wind=bool(wind or turb),wind_power=wind,turbulence_power=turb))
        for seed in range(start,start+count):
            obs,_=env.reset(seed=seed)
            ctrl=LandingFinish(calibration,base_config,FinishConfig(**spec['config']),pad_bounds_normalized(env.unwrapped))
            fuel=0.;first_pad=None;first_step=None;pre_vx=pre_theta=pre_vy=None
            pred_steps=pred_changed=settle_steps=settle_changed=0;opposite_peak=0.;initial_theta=None
            for step in range(1,1001):
                active=env.phase==2 if args else obs[1]<=.45
                action=ctrl.command(obs,policy,active=active) if active or not args else 0
                pred_steps+=int(ctrl.mode=='predict');pred_changed+=int(ctrl.mode=='predict' and action!=ctrl.core_action)
                settle_steps+=int(ctrl.mode=='settle');settle_changed+=int(ctrl.mode=='settle' and action!=ctrl.core_action)
                nxt,_,term,trunc,_=env.step(action)
                fuel=env.combo_fuel if args else fuel+.3*(action==2)+.03*(action in (1,3))
                ctrl.update(obs,action,nxt,active=active,terminated=term,truncated=trunc)
                if first_step is None and any(nxt[6:8]):
                    first_step=step;raw=env.unwrapped;points=contact_sample(raw)['points']
                    first_pad=int(bool(points) and all(raw.helipad_x1<=x<=raw.helipad_x2 for x,y in points))
                    pre_vx=abs(float(obs[2]));pre_vy=float(obs[3]);initial_theta=float(obs[4]);pre_theta=float(np.degrees(abs(initial_theta)))
                if first_step is not None:
                    opposite_peak=max(opposite_peak,-np.sign(initial_theta)*float(np.degrees(nxt[4])))
                obs=nxt
                if term or trunc:break
            state=landing_state(env.unwrapped,obs,term,trunc)
            rows.append(dict(cohort=cohort,model=model,arm=spec['name'],seed=seed,wind=wind,turb=turb,
                success=state['physical_pad_success'],timeout=int(trunc and not term),crashed=state['crashed'],
                outside=state['stable_center_outside'],fuel=fuel,steps=step,first_pad=first_pad,first_step=first_step,
                precontact_vx=pre_vx,precontact_vy=pre_vy,precontact_theta_deg=pre_theta,
                crossed_opposite_5deg=int(initial_theta is not None and pre_theta>5 and opposite_peak>5),
                opposite_peak_deg=opposite_peak,predict_steps=pred_steps,predict_changed=pred_changed,
                settle_steps=settle_steps,settle_changed=settle_changed,gate_entries=ctrl.gate.entries,
                gate_releases=ctrl.gate.releases))
        env.close()
    return rows


def collect(jobs,workers):
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,future in enumerate(as_completed([pool.submit(run,j) for j in jobs]),1):
            rows.extend(future.result());print(f'Completed {i}/{len(jobs)} groups; {len(rows)} episodes',flush=True)
    df=pd.DataFrame(rows).sort_values(['cohort','model','arm','wind','turb','seed'])
    if df.duplicated(['cohort','model','arm','wind','turb','seed']).any():raise ValueError('Duplicate episodes')
    return df


def verify(out):
    p=json.loads((out/'protocol.json').read_text())
    for path,digest in p['dependencies'].items():
        if sha(ROOT/path)!=digest:raise ValueError(f'Changed dependency: {path}')
    prov=json.loads((out/'provenance.json').read_text())
    for path,digest in prov['source_sha256'].items():
        if sha(out/'source'/path)!=digest or sha(ROOT/path)!=digest:raise ValueError(f'Changed code: {path}; use a new study')
    return p


def eligible(df,name):
    d=df[df.arm==name];b=df[df.arm=='baseline']
    for wind,turb,loss in [(0,0,.01),(20,2,.03)]:
        if d[(d.wind==wind)&(d.turb==turb)].success.mean()<b[(b.wind==wind)&(b.turb==turb)].success.mean()-loss-1e-9:return False
    return d.timeout.mean()<=b.timeout.mean()+.01+1e-9


def validate(out,workers):
    source=verify_axis(AXIS)
    out.mkdir(parents=True,exist_ok=False)
    specs=candidates();deps=dict(source['dependencies'])
    for f in ('protocol.json','selected.json'):
        deps[(AXIS/f).relative_to(ROOT).as_posix()]=sha(AXIS/f)
    protocol=dict(version='landing-finish-v1',base_config=source['base_config'],axis_config={'torque_alpha':.1,'torque_gain':0.},
        historical_seeds=list(SEEDS),fresh_seeds=source['fresh_seeds'],grid=GRID,
        validation=[640000,640019],historical_test=[650000,650099],fresh_test=[660000,660099],
        candidates=specs,dependencies=deps,
        selection='Historical validation only. Pick highest equal-grid success in each mechanism, preferring nominal loss<=1pp, 20/2 loss<=3pp and timeout rise<=1pp. If none eligible, test the best as non-eligible exploratory. Combine selected components and evaluate on the SAME validation seeds before locking.',
        tests='baseline, predict, settle, combined; no PPO updates. Baseline is locked axis force_only.',
        acceptance='For each of the THREE candidates, require BOTH cohorts: >=1pp mean gain; positive 98.333333% paired crossed-cluster bootstrap lower bound (Bonferroni for 3 comparisons); majority of model seeds improve; nominal loss<=1pp, 20/2 loss<=3pp, timeout increase<=1pp. Select the first passing arm in validation-ranked order. Otherwise retain baseline.',
        stop_rule='One validation search and one four-arm independent test only. No tuning on final test and no claim all possible versions of a failed mechanism are ineffective.',
        controls='Same reward, four actions, finite friction, natural sleeping success, frozen PPO/calibration. Engine-off gate never sets awake/terminated/state.',
        demo=dict(historical_model=42,fresh_model=101,historical_seed=650000,fresh_seed=660000,grid=[20,2],selection='Fixed before final testing, no outcome filtering'))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    names=['landing_finish.py','study_landing_finish.py','axis_adaptive.py','adaptive.py','study_adaptive.py','study_axis_adaptive.py',
           'study_probe.py','study_hover_factorial.py','contact_env.py','landing.py','rewards.py','descent.py','wind_focus.py','hover.py','friction_diagnostics.py','provenance.py']
    record_provenance(out,sources=[ROOT/'lunarlander'/n for n in names])
    df=collect([('historical',s,spec,source['base_config'],640000,20,GRID) for spec,s in product(specs,SEEDS)],workers)
    scores=df.groupby('arm').success.mean()
    def choose(prefix):
        pool=[s for s in specs if s['name'].startswith(prefix)]
        valid=[s for s in pool if eligible(df,s['name'])]
        return max(valid or pool,key=lambda s:scores[s['name']])
    pred,settle=choose('predict_'),choose('settle_')
    combined=dict(name='combined',config={**settle['config'],'lookahead':pred['config']['lookahead']})
    extra=collect([('historical',s,combined,source['base_config'],640000,20,GRID) for s in SEEDS],workers)
    df=pd.concat([df,extra],ignore_index=True);df.to_csv(out/'validation.csv',index=False)
    selected=[dict(specs[0]),dict(pred,name='predict'),dict(settle,name='settle'),combined]
    original_names={'predict':pred['name'],'settle':settle['name'],'combined':'combined'}
    scores=df.groupby('arm').success.mean()
    rank=sorted(['predict','settle','combined'],key=lambda n:-scores[original_names[n]])
    lock=dict(arms=selected,chosen_validation_names=original_names,adoption_priority=rank,
        validation_eligible={n:bool(eligible(df,original_names[n])) for n in rank},
        protocol_sha=sha(out/'protocol.json'),validation_sha=sha(out/'validation.csv'))
    (out/'selected.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
    print(scores.to_string(),flush=True);print('LOCKED',json.dumps(lock),flush=True)


def evaluate(out,workers,fresh=False):
    p=verify(out);lock=json.loads((out/'selected.json').read_text())
    if sha(out/'protocol.json')!=lock['protocol_sha'] or sha(out/'validation.csv')!=lock['validation_sha']:raise ValueError('Selection inputs changed')
    target=out/('fresh_episodes.csv' if fresh else 'episodes.csv')
    if target.exists():raise FileExistsError(target)
    cohort='fresh' if fresh else 'historical';start,end=p['fresh_test' if fresh else 'historical_test']
    seeds=p['fresh_seeds' if fresh else 'historical_seeds']
    df=collect([(cohort,s,spec,p['base_config'],start,end-start+1,p['grid']) for spec,s in product(lock['arms'],seeds)],workers)
    df.to_csv(target,index=False);print(df.groupby('arm').success.mean().to_string(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('validate','test','fresh'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    if a.phase=='validate':validate(a.output,a.workers)
    else:evaluate(a.output,a.workers,a.phase=='fresh')


if __name__=='__main__':main()
