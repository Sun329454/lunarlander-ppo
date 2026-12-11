"""Check study completeness, frozen inputs, split separation and fresh starts."""
import argparse
import json
from pathlib import Path
import pandas as pd
from lunarlander.study_adaptive import verify, FRESH, model_path
from lunarlander.study_probe import sha
from lunarlander.paths import ROOT


def audit(study):
    protocol=verify(study)
    selected=json.loads((study/'selected.json').read_text())
    assert selected['protocol_sha']==sha(study/'protocol.json')
    assert selected['validation_sha']==sha(study/'validation.csv')
    expected=[('validation.csv',3,14,550000,20),('episodes.csv',3,3,560000,100),
              ('fresh_episodes.csv',5,3,600000,100)]
    sets=[]; files={}
    for name,models,arms,start,count in expected:
        path=study/name
        d=pd.read_csv(path)
        assert len(d)==models*arms*15*count, (name,'wrong count')
        assert not d.duplicated(['model','arm','seed','wind','turb']).any(), name
        assert d.model.nunique()==models and d.arm.nunique()==arms, name
        assert set(d.seed)==set(range(start,start+count)), name
        sizes=d.groupby(['model','arm','wind','turb']).size()
        assert (sizes==count).all() and len(sizes)==models*arms*15, name
        assert set(map(tuple,d[['wind','turb']].drop_duplicates().to_numpy()))==set(map(tuple,protocol['grid']))
        assert d.success.isin([0,1]).all() and d.timeout.isin([0,1]).all()
        assert not ((d.success==1)&(d.timeout==1)).any()
        assert (d.loc[d.arm=='D0','changed']==0).all()
        sets.append(set(d.seed)); files[name]=dict(rows=len(d),sha256=sha(path))
    assert all(not sets[i]&sets[j] for i in range(len(sets)) for j in range(i))
    fresh_root=FRESH
    if (study/'fresh_cohort.json').exists():
        meta=json.loads((study/'fresh_cohort.json').read_text())
        fresh_root=Path(meta['root'])
        if not fresh_root.is_absolute():
            fresh_root=ROOT/fresh_root
        assert sha(fresh_root/'protocol.json')==meta['protocol_sha']
    fresh=json.loads((fresh_root/'frozen.json').read_text())
    for seed,digest in fresh:
        folder=fresh_root/f'seed{seed}'
        c=json.loads((folder/'config.json').read_text())
        end=json.loads((folder/'completed.json').read_text())
        assert c['initialization'] is None and c['initial_model_timesteps']==0
        assert end['actual_steps']==2097152
        assert sha(model_path('fresh',seed,fresh_root))==digest==end['best_sha256']
        assert not set(c['validation_seeds']) & sets[2]
    return dict(status='passed',files=files,fresh_models=5,
                fresh_total_steps=5*2097152,verified='frozen source/model hashes; complete paired grid; disjoint validation/test; fresh initialization; timeout cannot be success')


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args()
    result=audit(a.study)
    (a.study/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
