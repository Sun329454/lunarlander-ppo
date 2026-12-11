"""Paired active vs passive disturbance sensing in LunarLander."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
import math
import sys
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from .study_hover_factorial import FinalAttitude, FRICTION_ENV_ID, ROOT, SEEDS, STEPS, sha
from .rewards import LandingReward
from .wind_focus import FocusedWind
from .landing import landing_state
from .provenance import record_provenance

OUT=ROOT/'artifacts/active_probe_v1'
SOURCE=ROOT/'artifacts/hover_timing_v1'
GRID=list(product((0,5,10,15,20),(0,1,2)))
ARMS=('D0','D1','H0','H1')

def source(seed):
    return SOURCE/f'uniform_{seed}/best_model.zip'

def load(path):
    return PPO.load(path,device='cpu')

def actor(model):
    """Single-env frozen inference without per-step Torch dispatch."""
    layers=[(layer.weight.detach().numpy().T.copy(),layer.bias.detach().numpy().copy())
            for layer in [*model.policy.mlp_extractor.policy_net,model.policy.action_net]
            if isinstance(layer,torch.nn.Linear)]
    def predict(x):
        for w,b in layers[:-1]:
            x=np.tanh(x@w+b)
        w,b=layers[-1]
        return int(np.argmax(x@w+b))
    return predict

def wind_label(raw):
    if not raw.enable_wind or any(leg.ground_contact for leg in raw.legs):
        return (0.,0.)
    def wave(i):
        return math.tanh(math.sin(.02*i)+math.sin(math.pi*.01*i))
    return (wave(raw.wind_idx)*raw.wind_power,wave(raw.torque_idx)*raw.turbulence_power)

def features(s,a):
    """Action-conditional basis for wind-free linear/angular velocity increments."""
    x=[1.,s[2],s[3],s[5],math.sin(s[4]),math.cos(s[4])]
    return np.outer(np.eye(4)[a],x).ravel()

class Probe(gym.Wrapper):
    def __init__(self,mode,prefix,window=None,fit=None,grid=None,telemetry=False,render_mode=None):
        env=gym.make(FRICTION_ENV_ID,continuous=False,render_mode=render_mode,**({} if grid is None else
                     dict(enable_wind=bool(any(grid)),wind_power=grid[0],turbulence_power=grid[1])))
        if grid is None:
            env=FocusedWind(env)
        super().__init__(FinalAttitude(LandingReward(env,'descent-v1'),conditional=False))
        self.mode,self.prefix,self.window,self.fit=mode,prefix,window,fit
        self.telemetry=telemetry
        self.observation_space=gym.spaces.Box(np.r_[env.observation_space.low,[0,0,-1,-20,-2,0,0]].astype('f'),
             np.r_[env.observation_space.high,[2,1,1,20,2,1,1]].astype('f'))
    def obs(self):
        h=self.arm.startswith('H')
        mode=(1 if h else -1) if self.phase==1 else 0
        return np.asarray([*self.state,self.phase,self.remaining/10,mode,*self.est,
                           float(self.valid), min(self.age/100,1.) if self.valid else 0.],dtype='f')
    def reset(self,**kwargs):
        self.state,info=self.env.reset(**kwargs)
        self.arm=self.mode if self.mode!='mixed' else ('D0','H0')[self.unwrapped.np_random.integers(2)]
        self.phase=self.remaining=self.age=self.n=self.post=self.combo_fuel=0
        self.first_y=self.end_y=self.start_state=None
        self.first_on_pad=None
        self.valid=False
        self.est=np.zeros(2)
        self.records=[]; self.future=[]
        return self.obs(),info
    def step(self,action):
        s=self.state
        phase=self.phase
        if phase==0:
            action=self.prefix(self.obs()[:10])
        elif phase==1 and self.window is not None:
            action=self.window(self.obs()*WINDOW_MASK)
        label=wind_label(self.unwrapped) if self.telemetry else None
        y,r,t,tr,info=self.env.step(action)
        self.combo_fuel += .3*(action==2)+.03*(action in (1,3))
        self.state=y
        contact=bool(y[6] or y[7])
        if contact and self.first_on_pad is None and self.telemetry:
            from .friction_diagnostics import contact_sample
            raw=self.unwrapped
            pts=contact_sample(raw)['points']
            self.first_on_pad=int(bool(pts) and all(raw.helipad_x1<=p[0]<=raw.helipad_x2 for p in pts))
        if phase==0 and s[1]>.45>=y[1] and not(contact or t or tr):
            self.phase,self.remaining=1,10
            self.first_y=float(y[1]);self.start_state=y.copy()
        elif phase==1:
            self.remaining-=1
            if not(contact or t or tr):
                self.records.append((features(s,action),y[[2,5]]-s[[2,5]],label))
                if self.arm.startswith('H'):
                    v=info['target_vy']
                    def cost(ref):
                        return .4*min(4.,((float(y[3])-ref)/.35)**2)
                    r+=cost(v)-cost(max(v,-.03))
            if self.remaining==0 or contact or t or tr:
                self.phase,self.remaining=2,0
                self.end_y=float(y[1])
                if len(self.records)==10 and self.arm.endswith('1'):
                    self.est=estimate(self.records,self.fit)
                    self.valid=True
        elif phase==2:
            self.post+=1
            self.age+=1
            if self.telemetry and len(self.future)<5 and not contact and self.first_on_pad is None:
                self.future.append(label)
        if contact and self.phase==0:
            self.phase=2
        self.n+=1
        return self.obs(),r,t,tr,info

WINDOW_MASK=np.r_[np.ones(11),np.zeros(4)].astype('f')

def estimate(records,fit):
    X,Y,_=zip(*records)
    residual=np.mean(np.asarray(Y)-np.asarray(X)@fit['dynamics'],axis=0)
    return np.clip(np.r_[1.,residual]@fit['scale'],[-20,-2],[20,2])

def init(seed):
    torch.set_num_threads(1)
    model=load(source(seed)); params=model.get_parameters()
    control=actor(model)
    env=Probe('mixed',control)
    obs,_=env.reset(seed=seed)
    before=np.asarray(model.policy.get_distribution(torch.tensor(obs[:10][None])).distribution.probs.detach())
    values=model.policy.predict_values(torch.tensor(obs[:10][None])).detach().clone()
    names=list(dict(model.policy.named_parameters()))
    opt=params['policy.optimizer']
    for key in ['mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight']:
        idx=opt['param_groups'][0]['params'][names.index(key)]
        for mapping,k in [(params['policy'],key),*((opt['state'][idx],m) for m in ('exp_avg','exp_avg_sq'))]:
            mapping[k]=torch.nn.functional.pad(mapping[k],(0,5))
    model.observation_space=env.observation_space
    model._setup_model();model.set_parameters(params)
    np.testing.assert_allclose(model.policy.get_distribution(torch.tensor(obs[None])).distribution.probs.detach(),before,atol=1e-6)
    torch.testing.assert_close(model.policy.predict_values(torch.tensor(obs[None])).detach(),values)
    model.save(OUT/f'init_{seed}')
    env.close()
    v=make_vec_env(partial(Probe,'mixed',control),n_envs=16,seed=seed)
    model.set_env(v);model.set_random_seed(seed);model.learn(STEPS)
    model.save(OUT/f'window_{seed}')
    v.close()

def paired_windows(job):
    seed,start,count=job
    torch.set_num_threads(1)
    pre=actor(load(source(seed))); window=actor(load(OUT/f'window_{seed}'))
    rows=[]
    for grid in GRID:
        envs=[Probe(mode,pre,window,grid=grid,telemetry=True) for mode in ('D0','H0')]
        for ep in range(start,start+count):
            starts=[]
            for e in envs:
                o,_=e.reset(seed=ep)
                while True:
                    o,_,t,tr,_=e.step(pre(o[:10]) if e.phase==2 else 0)
                    if t or tr or e.post>=5:break
                starts.append(e.start_state)
                rows.append((seed,ep,grid,e.arm,e.first_y,e.end_y,e.records,e.future))
            if starts[0] is not None:
                np.testing.assert_array_equal(starts[0],starts[1])
        for e in envs:e.close()
    return rows

def fit_estimator(rows):
    calm=[rec for *_,grid,mode,y,z,recs,f in rows if grid==(0,0) for rec in recs]
    x,y,_=zip(*calm)
    dynamics=np.linalg.lstsq(x,y,rcond=1e-7)[0]
    X=[];Y=[]
    for *_,records,f in rows:
        if len(records)!=10:continue
        x,y,label=zip(*records)
        X.append(np.r_[1.,np.mean(y-np.asarray(x)@dynamics,axis=0)])
        Y.append(np.mean(label,axis=0))
    return dict(dynamics=dynamics,scale=np.linalg.lstsq(X,Y,rcond=None)[0])

def sensing():
    with ProcessPoolExecutor(3) as pool:
        def collect(start,count):
            return [r for batch in pool.map(paired_windows,[(s,start,count) for s in SEEDS]) for r in batch]
        fit=fit_estimator(collect(310000,40))
        np.savez(OUT/'estimator.npz',**fit)
        metrics=[]
        for s,ep,g,m,y,z,recs,f in collect(315000,30):
            row=dict(model=s,seed=ep,wind=g[0],turb=g[1],mode=m,n=len(recs),loss=None if z is None else y-z)
            if len(recs)==10:
                estimate_=estimate(recs,fit)
                truth=np.mean([r[2] for r in recs],axis=0)
                for k,i in [('F',0),('torque',1)]:
                    row[k]=estimate_[i];row[k+'_true']=truth[i]
                    if len(f)==5:row[k+'_future']=np.mean(f,axis=0)[i]
            metrics.append(row)
        pd.DataFrame(metrics).to_csv(OUT/'sensing.csv',index=False)

def components(seed):
    return actor(load(source(seed))),actor(load(OUT/f'window_{seed}')),dict(np.load(OUT/'estimator.npz'))

def train(job):
    arm,seed=job
    torch.set_num_threads(1)
    v=make_vec_env(partial(Probe,arm,*components(seed)),n_envs=16,seed=seed)
    model=PPO.load(OUT/f'init_{seed}',env=v,device='cpu',seed=seed)
    model.learn(STEPS)
    model.save(OUT/f'{arm}_{seed}');v.close()
    return (arm,seed,sha(OUT/f'{arm}_{seed}.zip'))

def evaluate(job):
    arm,seed,digest=job
    torch.set_num_threads(1)
    path=OUT/f'{arm}_{seed}.zip'
    assert sha(path)==digest
    policy=actor(load(path));args=components(seed)
    rows=[]
    for grid in GRID:
        e=Probe(arm,*args,grid=grid,telemetry=True)
        for ep in range(320000,320100):
            o,_=e.reset(seed=ep)
            while True:
                o,r,t,tr,_=e.step(policy(o) if e.phase==2 else 0)
                if t or tr:break
            result=landing_state(e.unwrapped,o,t,tr)
            rows.append(dict(arm=arm,model=seed,seed=ep,wind=grid[0],turb=grid[1],
                success=result['physical_pad_success'],timeout=int(tr),fuel=e.combo_fuel,
                triggered=e.first_y is not None,complete=len(e.records)==10,post_steps=e.post,
                first_pad=e.first_on_pad,first_y=e.first_y,end_y=e.end_y))
        e.close()
    return rows

def main():
    OUT.mkdir(exist_ok=False)
    frozen=json.loads((SOURCE/'frozen.json').read_text())
    assert all(sha(source(s))==h for a,s,h in frozen if a=='uniform')
    config=dict(source='hover_timing_v1/uniform',hashes={s:sha(source(s)) for s in SEEDS},grid=GRID,
                probe_steps=10,height=.45,budget=STEPS,calibration=[310000,310039],sensing=[315000,315029],
                test=[320000,320099],checkpoint='fixed final update',accept='H1-D1 >=3pp; >=2 positive model seeds; nominal and 20/2 loss <=3pp; timeout increase <=3pp')
    (OUT/'protocol.json').write_text(json.dumps(config,indent=2))
    record_provenance(OUT)
    with ProcessPoolExecutor(3) as pool:list(pool.map(init,SEEDS))
    sensing()
    with ProcessPoolExecutor(4) as pool:
        frozen=list(pool.map(train,product(ARMS,SEEDS)))
        (OUT/'frozen.json').write_text(json.dumps(frozen,indent=2))
        rows=[r for batch in pool.map(evaluate,frozen) for r in batch]
    df=pd.DataFrame(rows)
    assert len(df)==18000 and not df.duplicated(['arm','model','seed','wind','turb']).any()
    df.to_csv(OUT/'episodes.csv',index=False)

if __name__=='__main__': main()
