"""Crossed paired intervals for the fixed control family."""
from pathlib import Path
import numpy as np
import pandas as pd
from .study_unified import read,write,sha

def report(out,bootstrap):
    out=Path(out);p=read(out/'protocol.json');c=read(out/'control_protocol.json');df=pd.read_csv(out/'test.csv');rows=[]
    keys=['model','wind','turb','seed'];rng=np.random.default_rng(bootstrap['seed'])
    comparisons=c['primary_comparisons']+[['force_settle','D0']]
    for i,(a,b) in enumerate(comparisons):
        pair=df[df.arm==a].merge(df[df.arm==b],on=keys,suffixes=('_a','_b'),validate='one_to_one')
        if len(pair)!=len(p['training_seeds'])*len(p['grid'])*p['test']['count']:raise ValueError('Incomplete comparison')
        pair['delta']=pair.success_a-pair.success_b
        m=pair.pivot(index='model',columns=['seed','wind','turb'],values='delta').to_numpy().reshape(len(p['training_seeds']),p['test']['count'],len(p['grid'])).mean(axis=2)
        draws=[m[rng.integers(len(m),size=len(m))][:,rng.integers(m.shape[1],size=m.shape[1])].mean()*100 for _ in range(bootstrap['draws'])]
        alpha=.05/4 if i<4 else .05;lo,hi=np.quantile(draws,[alpha/2,1-alpha/2])
        rows.append(dict(candidate=a,baseline=b,delta_pp=pair.delta.mean()*100,ci_level=1-alpha,lower=lo,upper=hi,recovered=int((pair.delta==1).sum()),regressed=int((pair.delta==-1).sum()),positive_models=int((m.mean(axis=1)>0).sum())))
    pd.DataFrame(rows).to_csv(out/'comparisons.csv',index=False)
    df.groupby('arm').agg(success_rate=('success','mean'),n=('success','size'),timeout=('timeout','mean'),fuel=('fuel','mean')).to_csv(out/'summary.csv')
    write(out/'report_completed.json',dict(test_sha256=sha(out/'test.csv'),comparisons_sha256=sha(out/'comparisons.csv')))
