"""Read-only first-contact replay: speed, attitude and subsequent rotation.

This is descriptive reuse of the locked test set, never a tuning/validation set.
No controller, reward, contact or environment parameters are changed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from .study_adaptive import PRIOR, model_path
from .study_axis_adaptive import verify
from .study_probe import Probe, WINDOW_MASK, actor, components, load, sha


def sample(raw, obs, step, action):
    """Only read the world; no Step, force application or listener replacement."""
    contact=contact_sample(raw)
    return dict(step=step, action=action, x=float(obs[0]), y=float(obs[1]),
        vx=float(obs[2]), vy=float(obs[3]), theta=float(obs[4]), omega=float(raw.lander.angularVelocity),
        x_world=float(raw.lander.position.x), y_world=float(raw.lander.position.y),
        vx_world=float(raw.lander.linearVelocity.x), vy_world=float(raw.lander.linearVelocity.y),
        left=int(obs[6]), right=int(obs[7]), legs=int(obs[6])+int(obs[7]),
        crashed=int(raw.game_over), center_in_pad=int(raw.helipad_x1<=raw.lander.position.x<=raw.helipad_x2),
        touch_pad=int(bool(contact['points']) and all(raw.helipad_x1<=x<=raw.helipad_x2 for x,y in contact['points'])),
        slip_speed=contact['slip_speed'],
        margin=min((min(x-raw.helipad_x1,raw.helipad_x2-x) for x,y in contact['points']),default=np.nan))


def summarize(trace):
    contact_indices=[i for i,r in enumerate(trace) if r['legs']>0]
    if not contact_indices:
        return dict(first_step=None,first_pad=None)
    i=contact_indices[0]
    if i==0:
        raise ValueError('Need a pre-contact sample; reset must begin airborne')
    pre,first=trace[i-1],trace[i]
    post=trace[i:];early=[r for r in post if r['step']<=first['step']+10]
    after=[r for r in post if r['step']>first['step']]
    both=[r['step'] for r in post if r['legs']==2]
    crash=[r['step'] for r in post if r['crashed']]
    one_run=longest_one=0
    for row in post:
        one_run=one_run+1 if row['legs']==1 else 0
        longest_one=max(longest_one,one_run)
    return dict(first_step=first['step'],first_pad=first['touch_pad'],
        pre_vx=abs(pre['vx']),pre_vy=pre['vy'],pre_theta_deg=float(np.degrees(abs(pre['theta']))),
        pre_omega=abs(pre['omega']),pre_vx_world=abs(pre['vx_world']),
        pre_rotating_away=int(pre['theta']*pre['omega']>0),
        first_legs=first['legs'],first_center_in_pad=first['center_in_pad'],first_margin=first['margin'],
        first_omega=abs(first['omega']),omega_jump=first['omega']-pre['omega'],
        abs_omega_increase=abs(first['omega'])-abs(pre['omega']),
        early_samples=len(early),early_full_window=int(early[-1]['step']-first['step']>=10),
        peak_omega_02=max(abs(r['omega']) for r in early),
        peak_theta_02_deg=float(np.degrees(max(abs(r['theta']) for r in early))),
        tilt_growth_02_deg=float(np.degrees(max(abs(r['theta']) for r in early)-abs(pre['theta']))),
        early_one_leg_fraction=sum(r['legs']==1 for r in early)/len(early),
        both_by_02=int(bool(both) and both[0]-first['step']<=10),
        both_delay=None if not both else (both[0]-first['step'])/50,
        crash_delay=None if not crash else (crash[0]-first['step'])/50,
        post_duration=(post[-1]['step']-first['step'])/50,
        longest_one_leg_seconds=longest_one/50,
        post_peak_theta_deg=float(np.degrees(max(abs(r['theta']) for r in post))),
        post_center_shift=post[-1]['x_world']-first['x_world'],
        early_center_shift=early[-1]['x_world']-first['x_world'],
        early_slip_estimate=sum(r['slip_speed'] for r in early if r['legs']>0)/50,
        after_main_fraction=None if not after else sum(r['action']==2 for r in after)/len(after),
        final_legs=post[-1]['legs'],final_theta_deg=float(np.degrees(abs(post[-1]['theta']))),
        final_center_in_pad=post[-1]['center_in_pad'])


def outcome(state,truncated,terminated):
    if state['physical_pad_success']:return 'success'
    if state['crashed']:return 'body_collision'
    if state['out_of_bounds']:return 'out_of_bounds'
    if truncated and not terminated:return 'timeout'
    if state['stable_center_outside']:return 'stable_outside'
    return 'other'


def replay_one(env,policy,args,calibration,config,spec,seed,render_callback=None):
    obs,_=env.reset(seed=seed)
    ctrl=AxisCompensator(calibration,config,AxisConfig(**spec['config']))
    trace=[sample(env.unwrapped,obs,0,-1)];contacted=False;fuel=0.;first_step=None
    for step in range(1,1001):
        active=env.phase==2 if args else obs[1]<=.45
        action=ctrl.command(obs,policy) if active and not contacted else (policy(obs) if active or not args else 0)
        executed=action
        if args and env.phase==0:executed=env.prefix(obs[:10])
        elif args and env.phase==1 and env.window is not None:executed=env.window(obs*WINDOW_MASK)
        nxt,_,term,trunc,_=env.step(action)
        fuel=env.combo_fuel if args else fuel+.3*(action==2)+.03*(action in (1,3))
        if active and not contacted:ctrl.update(obs,action,nxt,terminated=term,truncated=trunc)
        contact=bool(any(nxt[6:8]));contacted|=contact
        if contact and first_step is None:first_step=step
        row=sample(env.unwrapped,nxt,step,executed);trace.append(row)
        if render_callback:render_callback(env,row,first_step,term,trunc)
        obs=nxt
        if term or trunc:break
    state=landing_state(env.unwrapped,obs,term,trunc)
    result=dict(success=state['physical_pad_success'],timeout=int(trunc and not term),fuel=fuel,steps=step,
                outcome=outcome(state,trunc,term),**summarize(trace))
    return result,trace


def run(job):
    cohort,model,spec,config,start,count,out=job
    torch.set_num_threads(1)
    policy=actor(load(model_path(cohort,model)))
    args=components(model) if cohort=='historical' else None
    calibration=dict(np.load(PRIOR/'estimator.npz'))
    env=(Probe('D0',*args,grid=(20,2),telemetry=True) if args else
         gym.make(FRICTION_ENV_ID,continuous=False,enable_wind=True,wind_power=20,turbulence_power=2))
    rows=[];traces=[]
    try:
        for seed in range(start,start+count):
            result,trace=replay_one(env,policy,args,calibration,config,spec,seed)
            key=dict(cohort=cohort,model=model,arm=spec['name'],seed=seed,wind=20,turb=2)
            rows.append(dict(**key,**result))
            if result['first_step'] is not None:
                traces.extend(dict(**key,**row) for row in trace if row['step']>=result['first_step']-25)
    finally:env.close()
    pd.DataFrame(traces).to_csv(Path(out)/'traces'/f'{cohort}_{model}_{spec["name"]}.csv.gz',index=False)
    return rows


def assert_replay(source,replayed):
    keys=['cohort','model','arm','seed','wind','turb']
    if replayed.duplicated(keys).any():raise ValueError('Duplicate replay')
    src=source.set_index(keys).sort_index();new=replayed.set_index(keys).sort_index()
    if not src.index.equals(new.index):raise ValueError('Missing replay episodes')
    for k in ('success','timeout','fuel','steps','first_step','first_pad'):
        np.testing.assert_allclose(src[k],new[k],atol=1e-8,rtol=0,equal_nan=True,err_msg=k)
    for a,b,mult in [('precontact_vx','pre_vx',1),('precontact_vy','pre_vy',1),
                     ('precontact_theta','pre_theta_deg',180/np.pi),('precontact_omega','pre_omega',2.5)]:
        np.testing.assert_allclose(src[a]*mult,new[b],atol=2e-6,rtol=0,equal_nan=True,err_msg=a)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=ROOT/'artifacts/axis_adaptive_v1')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    base=verify(a.study)
    lock=json.loads((a.study/'selected.json').read_text())
    if sha(a.study/'protocol.json')!=lock['protocol_sha'] or sha(a.study/'validation.csv')!=lock['validation_sha']:
        raise ValueError('Changed locked selection')
    source=pd.concat([pd.read_csv(a.study/f) for f in ('episodes.csv','fresh_episodes.csv')],ignore_index=True)
    source=source[(source.wind==20)&(source.turb==2)]
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'traces').mkdir()
    protocol=dict(source=str(a.study.resolve()),source_hashes={f:sha(a.study/f) for f in
        ('protocol.json','selected.json','episodes.csv','fresh_episodes.csv')},
        grid=[20,2],episodes=1600,scope='All 100 strong-wind episodes per model and arm; descriptive reuse of test data, no tuning.',
        primary='candidate first_pad==1; report historical/fresh separately; reference is sensitivity context.',
        precontact='One physical frame before first real foot contact, not velocity after impact.',
        early_window='First contact through +10 steps (0.2s), stop at termination; never fill missing future samples.',
        bins=dict(vx_normalized=.3,angle_degrees=20),
        units=dict(vx='Gymnasium normalized; multiply by 5 for Box2D world units/s',omega='rad/s from Box2D',theta='degrees in summaries; radians in traces'),
        caveat='Net angular-velocity jump includes all physics in that step, not isolated collision impulse. Groups differ in initial states, model and subsequent actions.')
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    record_provenance(a.output)
    specs=[base['candidates'][0],{**lock['selected'],'name':'candidate'}]
    jobs=[]
    for cohort in ('historical','fresh'):
        start,end=base['historical_test' if cohort=='historical' else 'fresh_test']
        for model in base['historical_seeds' if cohort=='historical' else 'fresh_seeds']:
            for spec in specs:jobs.append((cohort,model,spec,base['base_config'],start,end-start+1,a.output))
    rows=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for i,job in enumerate(as_completed([pool.submit(run,j) for j in jobs]),1):
            rows.extend(job.result());print(f'Replayed {i}/{len(jobs)} groups ({len(rows)} episodes)',flush=True)
    df=pd.DataFrame(rows).sort_values(['cohort','model','arm','seed'])
    assert_replay(source,df)
    df.to_csv(a.output/'episodes.csv',index=False)
    (a.output/'replay_check.json').write_text(json.dumps(dict(status='passed',episodes=len(df),
        checked='Exact outcomes, first contact, fuel, length and precontact measurements match locked test rows.'),indent=2),encoding='utf-8')
    print('Replay invariance passed',flush=True)


if __name__=='__main__':main()
