"""Neural-Fly composite adaptation with LunarLander four-action allocation."""
import json
import importlib.util
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
import torch
from torch import nn
from .study_probe import (ROOT, OUT as PRIOR, GRID, SEEDS, Probe, actor, load, components,
                          wind_label, landing_state, sha)
from .provenance import record_provenance

OUT=ROOT/'artifacts/neural_fly_v1'
DOMAIN_COUNT=len(GRID)
HORIZON=12

def inputs(s,a):
    return np.r_[s[2:6],np.sin(s[4]),np.cos(s[4]),np.eye(4)[a]].astype('f')

def collect(seed):
    torch.set_num_threads(1)
    control=actor(load(PRIOR/f'D0_{seed}.zip')); args=components(seed)
    X=[]; Y=[]; domains=[]
    for domain,grid in enumerate(GRID):
        e=Probe('D0',*args,grid=grid)
        for ep in range(370000,370012):
            o,_=e.reset(seed=ep); xs=[];ys=[]
            while True:
                a=control(o) if e.phase==2 else 0
                phase=e.phase
                f=wind_label(e.unwrapped)
                p,_,t,tr,_=e.step(a)
                if phase==2 and not(t or tr or p[6] or p[7]):
                    xs.append(inputs(o,a));ys.append(f)
                    if len(xs)==HORIZON:
                        X.append(xs);Y.append(ys);domains.append(domain);xs=[];ys=[]
                o=p
                if t or tr or o[6] or o[7]:break
        e.close()
    return np.array(X),np.array(Y),np.array(domains)

def fit():
    with ProcessPoolExecutor(3) as pool:
        batches=list(pool.map(collect,SEEDS))
    X,Y,D=[torch.tensor(np.concatenate(v)) for v in zip(*batches)]
    X=X.float();Y=Y.float()/torch.tensor([20.,2.])
    torch.manual_seed(907)
    path=Path(os.environ['NEURAL_FLY_ROOT'])/'mlmodel.py'
    spec=importlib.util.spec_from_file_location('neural_fly_upstream',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_default_dtype(torch.float32)
    options=dict(dim_x=10,dim_a=4,num_c=DOMAIN_COUNT)
    phi=module.Phi_Net(options).float()
    adv=module.H_Net_CrossEntropy(options).float()
    opt=torch.optim.Adam(phi.parameters(),lr=.002); cls=torch.optim.Adam(adv.parameters(),lr=.002)
    for _ in range(18):
        for ids in torch.randperm(len(D)).split(128):
            z=phi(X[ids].reshape(-1,10)).reshape(len(ids),HORIZON,4)
            # Within-segment support/query split. The online controller fits fresh coefficients.
            support=z[:,::2];target=Y[ids,::2]
            tr=support.transpose(1,2)
            coef=torch.linalg.solve(tr@support+.02*torch.eye(4),tr@target)
            pred=z[:,1::2]@coef
            summary=z.mean(dim=1)
            cls.zero_grad()
            nn.functional.cross_entropy(adv(summary.detach()),D[ids]).backward()
            cls.step()
            loss=(pred-Y[ids,1::2]).square().mean()-.01*nn.functional.cross_entropy(adv(summary),D[ids])
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(phi.parameters(),1.);opt.step()
    weights={k:v.detach().numpy() for k,v in phi.state_dict().items()}
    np.savez(OUT/'basis.npz',**weights,segments=len(D))

class Adaptive:
    """Discrete composite update on normalized horizontal force and moment."""
    def __init__(self,kind,gain,representation,calibration):
        self.kind,self.gain=kind,gain
        self.rep=representation
        self.dynamics=calibration['dynamics'].reshape(4,6,2)
        self.scale=calibration['scale']
        self.units=np.array([20.,2.])
        self.coeff=np.zeros((4,2))
        self.P=np.eye(4)*.15
        self.disturbance=np.zeros(2)

    def update(self,s,a,y):
        if self.kind=='constant':
            phi=np.array([0.,0.,0.,1.])
        else:
            r=self.rep
            hidden=inputs(s,a)
            for i in (1,2,3):
                hidden=np.maximum(0,r[f'fc{i}.weight']@hidden+r[f'fc{i}.bias'])
            phi=np.r_[r['fc4.weight']@hidden+r['fc4.bias'],1.]
        x=np.array([1.,s[2],s[3],s[5],np.sin(s[4]),np.cos(s[4])])
        residual=y[[2,5]]-s[[2,5]]-x@self.dynamics[a]
        measurement=np.clip((np.r_[1.,residual]@self.scale)/self.units,-2.,2.)
        predicted=phi@self.coeff
        P=self.P/.985+np.eye(4)*.0008
        p=P@phi
        k=p/(.22+phi@p)
        self.P=P-np.outer(k,p)
        tracking=np.clip([y[2]+.8*y[0],y[5]+.8*y[4]],-1.,1.)
        if self.kind=='prediction':
            tracking[:]=0
        self.coeff=.999*self.coeff+np.outer(k,measurement-predicted+.25*tracking)
        self.disturbance=np.clip(phi@self.coeff,-1.,1.)

    def command(self,o,policy):
        # Feed forward estimated lateral force via an attitude-reference offset.
        # The frozen nominal feedback policy allocates this reference to four engines.
        target=o.copy()
        f,tau=self.gain*self.disturbance
        target[4]-=.25*f
        target[5]+=.30*tau
        target[2]+=.15*f
        return policy(target)

def run(job):
    seed,kind,gain,start,count,grids=job
    torch.set_num_threads(1)
    policy=actor(load(PRIOR/f'D0_{seed}.zip'))
    args=components(seed)
    representation=dict(np.load(OUT/'basis.npz'))
    rows=[]
    for grid in grids:
        env=Probe('D0',*args,grid=grid,telemetry=True)
        for ep in range(start,start+count):
            o,_=env.reset(seed=ep)
            ctrl=Adaptive(kind,gain,representation,args[-1])
            active=True
            changed=0; count_air=0
            while True:
                airborne=active and env.phase==2 and gain!=0
                nominal=policy(o) if env.phase==2 else 0
                action=ctrl.command(o,policy) if airborne else nominal
                changed+=int(action!=nominal)
                count_air+=int(airborne)
                nxt,_,t,tr,_=env.step(action)
                if nxt[6] or nxt[7]:active=False
                if airborne and active and not(t or tr):ctrl.update(o,action,nxt)
                o=nxt
                if t or tr:break
            state=landing_state(env.unwrapped,o,t,tr)
            rows.append(dict(model=seed,arm=kind,gain=gain,seed=ep,wind=grid[0],turb=grid[1],
                             success=state['physical_pad_success'],fuel=env.combo_fuel,
                             timeout=int(tr),first_pad=env.first_on_pad,changed=changed,active_steps=count_air))
        env.close()
    return rows

def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    gains=[.5,1.,2.]
    config=dict(grid=GRID,source='frozen D0, same normal-descent prefix; unchanged uniform reward',
                source_hashes={s:sha(PRIOR/f'D0_{s}.zip') for s in SEEDS},representation_fit=[370000,370011],
                validation=[374000,374011],test=[380000,380099],gains=gains,
                selection='highest validation equal-grid success; smaller gain on tie',
                adopt='NF vs D0 >=3pp, >=2 seeds positive, nominal and 20/2 losses <=3pp; timeout rise <=3pp',
                upstream='aerorobotics/neural-fly@0ed50246b1f1db194e8f0726749351636d3501bf',
                variants=['D0','constant','prediction','composite'])
    if (OUT/'protocol.json').exists():raise FileExistsError(OUT/'protocol.json')
    (OUT/'protocol.json').write_text(json.dumps(config,indent=2))
    record_provenance(OUT)
    fit()
    with ProcessPoolExecutor(4) as pool:
        def collect(jobs):
            return pd.DataFrame([r for batch in pool.map(run,jobs) for r in batch])
        val=collect([(s,'composite',g,374000,12,GRID) for g,s in product(gains,SEEDS)])
        val.to_csv(OUT/'validation.csv',index=False)
        best=float(val.groupby('gain').success.mean().idxmax())
        (OUT/'selected.json').write_text(json.dumps(dict(gain=best,basis_sha=sha(OUT/'basis.npz'))))
        test=collect([(s,a,0. if a=='D0' else best,380000,100,GRID)
                      for a,s in product(config['variants'],SEEDS)])
    assert len(test)==18000 and not test.duplicated(['arm','model','wind','turb','seed']).any()
    test.to_csv(OUT/'episodes.csv',index=False)
if __name__=='__main__':main()
