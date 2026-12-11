"""Matched duration anchor and four-arm long-window factorial PPO study."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from itertools import product
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from .common import SCENARIOS
from .contact_env import FRICTION_ENV_ID
from .friction_diagnostics import contact_episode
from .hover import HoverWindow
from .paths import ROOT
from .provenance import record_provenance
from .rewards import LandingReward, pad_bounds_normalized
from .study_reward import sha
from .train import Validation
from .wind_focus import FocusedWind

OUT = ROOT/'artifacts/hover_factorial_v1_verified'
ARMS = {'short':(10,False,False), 'long':(20,False,False),
        'angle':(20,True,False), 'six':(20,False,True), 'both':(20,True,True)}
SEEDS = (42,43,44)
SCENES = ('nominal','wind','wind_only_20','combined_20_2')
STEPS = 262144
ACTIONS = np.array([[-1,0],[-1,-1],[1,0],[-1,1],[1,-1],[1,1]],dtype=np.float32)

class Combined(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(6)

    def action(self, action):
        return ACTIONS[action]


def ramp(value):
    return min(1.,max(0.,float(value)))


class FinalAttitude(gym.Wrapper):
    def __init__(self, env, conditional=True):
        super().__init__(env)
        self.conditional = conditional

    def reset(self, **kwargs):
        self.contacted = False
        self.attitude_total = 0.
        return self.env.reset(**kwargs)

    def step(self, action):
        obs,r,t,tr,info = self.env.step(action)
        x,y,vx,vy,theta,omega,left,right = obs[:8]
        self.contacted |= bool(left or right)
        cost = 0.
        if not (self.contacted or t or tr) and vy < 0:
            gate = ramp((.15-y)/.15)
            if self.conditional:
                lo,hi = pad_bounds_normalized(self.unwrapped)
                d = x-(lo+hi)/2
                gate *= ramp((hi-lo-abs(d))/((hi-lo)/2)) * ramp((.12-np.sign(d)*vx)/.12)
            cost = float(gate*(.30*min(1.,(theta/.35)**2)+.15*min(1.,(omega/.30)**2)))
            r -= cost
        self.attitude_total += cost
        info = {**info, 'attitude_cost': cost, 'attitude_episode_cost': self.attitude_total}
        if 'training_episode_return' in info:
            info['training_episode_return'] -= self.attitude_total
        return obs,r,t,tr,info


TIMING_ARMS = {'short': (10,False,False), 'uniform': (10,'uniform',False),
               'conditional': (10,True,False)}

def environment(arm, scene='nominal', training=False):
    duration,attitude,six = (ARMS | TIMING_ARMS)[arm]
    env = gym.make(FRICTION_ENV_ID,continuous=six,**SCENARIOS[scene])
    if six:
        env = Combined(env)
    if training:
        env = LandingReward(FocusedWind(env),'descent-v1')
    env = HoverWindow(env,change_reward=training,window_steps=duration)
    return FinalAttitude(env,conditional=attitude!="uniform") if training and attitude else env


def expand_actions(model,space):
    params=model.get_parameters()
    optim=params['policy.optimizer']
    names=list(dict(model.policy.named_parameters()))
    for name in ('action_net.weight','action_net.bias'):
        weight=params['policy'][name]
        ids=optim['param_groups'][0]['params']
        moments=optim['state'][ids[names.index(name)]]
        # Preserve the old logits; start new actions below the side-action logits.
        extra=weight[[1,3]].clone()
        if name.endswith('bias'):
            extra-=2.
        params['policy'][name]=torch.cat((weight,extra))
        for k in ('exp_avg','exp_avg_sq'):
            moments[k]=torch.cat((moments[k],torch.zeros_like(extra)))
    model.action_space=space
    model._setup_model()
    model.set_parameters(params)


def source(seed):
    return ROOT/f'artifacts/conditional_hover_v1/runs/guided_seed{seed}/best_model.zip'


def train(task, out=OUT, validation_start=238000):
    arm,seed=task
    torch.set_num_threads(1)
    folder=out/f'{arm}_{seed}'
    folder.mkdir()
    env=make_vec_env(partial(environment,arm,training=True),n_envs=16,seed=seed)
    model=PPO.load(source(seed),seed=seed,device='cpu')
    if env.action_space.n == 6:
        expand_actions(model,env.action_space)
    model.set_env(env)
    cb=Validation(folder,131072,('nominal','wind','combined_20_2'),validation_start,25,
                  'friction-v1','physical-pad',evaluation_factory=partial(environment,arm))
    model.learn(STEPS,callback=cb)
    assert model.num_timesteps==STEPS
    env.close()
    return arm,seed,sha(folder/'best_model.zip')


def evaluate(task, out=OUT, test_start=240000):
    arm,seed,digest=task
    torch.set_num_threads(1)
    path=out/f'{arm}_{seed}/best_model.zip'
    assert sha(path)==digest
    model=PPO.load(path,device='cpu')
    rows=[]
    for scene in SCENES:
        env=environment(arm,scene)
        for ep in range(test_start,test_start+100):
            extra=dict(x30=None,out30=None,omega_contact=None,combo=0)
            previous=None
            hit=False
            def observe(environment,row):
                nonlocal previous,hit
                if row['action'] in (4,5):
                    extra['combo']+=1
                if not hit and (row['left_contact'] or row['right_contact']):
                    hit=True
                    if previous:
                        extra['omega_contact']=abs(previous['angular_velocity'])
                if not hit and previous and previous['y']>.30>=row['y'] and extra['x30'] is None:
                    extra.update(x30=abs(row['x']),out30=int(row['x']*row['vx']>0))
                previous=row
            rec=contact_episode(model,ep,scene,env,on_step=observe)
            rows.append(dict(**rec,**extra,arm=arm,training_seed=seed,**env.stats))
        env.close()
    return rows


def main():
    OUT.mkdir(exist_ok=False)
    protocol=dict(arms=ARMS,seeds=SEEDS,steps=STEPS,validation=[238000,238024],
                  test=[240000,240099],scenes=SCENES,initial={s:sha(source(s)) for s in SEEDS},
                  comparison='vs short for adoption; vs long for factorial effects; nominal loss <=3pp, strong timeout increase <=3pp, strong gain >=5pp and >=2 improving seeds',
                  secondary='precontact absolute theta/omega; final rest conditional on first foot on pad; error/outward at y=.30')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    record_provenance(OUT)
    with ProcessPoolExecutor(5) as pool:
        frozen=list(pool.map(train,product(ARMS,SEEDS)))
        (OUT/'frozen.json').write_text(json.dumps(frozen,indent=2))
        records=[row for batch in pool.map(evaluate,frozen) for row in batch]
    df=pd.DataFrame(records)
    assert len(df)==6000 and not df.duplicated(['arm','training_seed','scenario','seed']).any()
    df.to_csv(OUT/'episodes.csv',index=False)

if __name__=='__main__':
    main()
