"""Matched normal-descent control with zero, once-only or rolling estimates."""
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from .study_probe import (OUT as PRIOR, GRID, SEEDS, STEPS, Probe, components, actor, load,
                          estimate, features, sha, wind_label, landing_state)
from .provenance import record_provenance

OUT=PRIOR.parent/'rolling_wind_v1'
START=340000

class Rolling(Probe):
    def __init__(self,*args,update=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.update=update

    def reset(self,**kwargs):
        self.buffer=deque(maxlen=10)
        self.contact=False
        self.last_errors=None
        self.at_contact=None
        self.updates=0
        return super().reset(**kwargs)

    def step(self,action):
        before=self.state
        phase=self.phase
        label=wind_label(self.unwrapped) if self.telemetry else None
        obs,reward,t,tr,info=super().step(action)
        if phase==1 and self.phase==2 and len(self.records)==10:
            self.buffer.extend(self.records)
            self.initial_est=estimate(self.buffer,self.fit)
        if not self.contact and any(self.state[6:8]):
            self.at_contact=self.last_errors
            self.contact=True
        if phase==2 and self.buffer and not(self.contact or t or tr):
            self.buffer.append((features(before,action),self.state[[2,5]]-before[[2,5]],label))
            current=estimate(self.buffer,self.fit)
            self.updates+=1
            if self.update:
                self.est=current
                self.age=0
                obs=self.obs()
            if self.telemetry:
                truth=np.mean([row[2] for row in self.buffer],axis=0)
                self.last_errors=np.r_[abs(current-truth),abs(self.initial_est-truth)]
        return obs,reward,t,tr,info

def train(seed):
    torch.set_num_threads(1)
    vec=make_vec_env(partial(Rolling,'D1',*components(seed)),n_envs=16,seed=seed)
    model=PPO.load(PRIOR/f'init_{seed}',env=vec,device='cpu',seed=seed)
    model.learn(STEPS)
    assert model.num_timesteps==STEPS
    path=OUT/f'rolling_{seed}.zip'
    model.save(path)
    vec.close()
    return 'rolling',seed,str(path),sha(path)

def evaluate(task):
    name,seed,path,digest=task
    torch.set_num_threads(1)
    assert sha(Path(path))==digest
    policy=actor(load(path))
    args=components(seed)
    rows=[]
    for grid in GRID:
        # Shadow both estimates on the no-input policy for a same-trajectory comparison.
        if name=='D0':
            e=Rolling('D0',*args,update=False,grid=grid,telemetry=True)
        elif name=='rolling':
            e=Rolling('D1',*args,grid=grid,telemetry=True)
        else:
            e=Probe('D1',*args,grid=grid,telemetry=True)
        for ep in range(START,START+100):
            o,_=e.reset(seed=ep)
            while True:
                o,r,t,tr,_=e.step(policy(o) if e.phase==2 else 0)
                if t or tr:break
            result=landing_state(e.unwrapped,o,t,tr)
            errors=getattr(e,'at_contact',None)
            rows.append(dict(arm=name,model=seed,seed=ep,wind=grid[0],turb=grid[1],
                             success=result['physical_pad_success'],timeout=int(tr),fuel=e.combo_fuel,
                             first_pad=e.first_on_pad,complete=len(e.records)==10,
                             **dict(zip(('rolling_F','rolling_tau','once_F','once_tau'),
                                        errors if errors is not None else [None]*4))))
        e.close()
    return rows

def main():
    OUT.mkdir(exist_ok=False)
    controls=[(a,s,str(PRIOR/f'{a}_{s}.zip'),h) for a,s,h in json.loads((PRIOR/'frozen.json').read_text()) if a in ('D0','D1')]
    assert len(controls)==6
    protocol=dict(test=[START,START+99],estimator=sha(PRIOR/'estimator.npz'),controls=controls,
                  training_seeds=SEEDS,steps=STEPS,grid=GRID,source='same uniform expanded inputs and optimizer',
                  comparison='rolling vs D0 for adoption, vs D1 for update timing; gain >=3pp vs D0, >=2 seeds positive; zero wind and 20/2 loss <=3pp; timeout increase <=3pp',
                  update='trailing 10 completed transitions before first contact. At contact hold last value; age continues to advance.',
                  diagnostics='paired shadow estimates on D0 immediately before first foot contact vs actual last ten-step mean')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    record_provenance(OUT)
    with ProcessPoolExecutor(3) as pool:
        models=controls+list(pool.map(train,SEEDS))
        (OUT/'frozen.json').write_text(json.dumps(models,indent=2))
        df=pd.DataFrame([row for batch in pool.map(evaluate,models) for row in batch])
    assert len(df)==13500 and not df.duplicated(['arm','model','seed','wind','turb']).any()
    df.to_csv(OUT/'episodes.csv',index=False)
if __name__=='__main__':main()
