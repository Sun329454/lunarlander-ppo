"""Summarize the matched D0 trials, preserving shared environment-seed clusters."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
chunks = sorted((root / 'evaluations').glob('*.csv'))
if chunks:
    data = pd.concat([pd.read_csv(p) for p in chunks], ignore_index=True)
else:
    data = pd.read_csv(root / 'episodes.csv', float_precision='round_trip')
keys = ['model','wind','turb','seed']
expected = pd.MultiIndex.from_product([range(201,206),[0,5,10,15,20],[0,1,2],range(928000,928100)],names=keys)
assert set(data.arm)=={'hover','normal'} and len(data)==15000 and not data.duplicated(keys+['arm']).any()
for arm,g in data.groupby('arm'):
    assert g.set_index(keys).index.sort_values().equals(expected)
assert data.groupby(keys).initial_hash.nunique().eq(1).all()
if chunks:
    data.sort_values(keys+['arm']).to_csv(root/'episodes.csv',index=False)
data.groupby(['wind','turb','arm']).success.mean().unstack().to_csv(root/'ablation_grid.csv')
data.groupby(['model','arm']).success.mean().unstack().to_csv(root/'ablation_models.csv')
def summary(g):
    vals=g.groupby('arm').success.mean()
    diff=g.groupby(['model','seed','arm']).success.mean().unstack()
    matrix=(diff.hover-diff.normal).unstack().to_numpy()*100
    rng=np.random.default_rng(20261212)
    i=rng.integers(0,5,(20000,5,1))
    j=rng.integers(0,100,(20000,1,100))
    ci=np.quantile(matrix[i,j].mean(axis=(1,2)),[.025,.975])
    return [100*vals.normal,100*vals.hover,matrix.mean(),*ci]
groups={'全风况':data,'无风':data.query('wind==0 and turb==0'),'纯强横风':data.query('wind==20 and turb==0'),'强组合风':data.query('wind==20 and turb==2')}
results=pd.DataFrame({name:summary(g) for name,g in groups.items()},index=['normal','hover','delta_pp','lower95','upper95']).T
results.to_csv(root/'ablation_summary.csv')
print(results.round(3))
print(data.groupby(['model','arm']).success.mean().unstack())
print(data.groupby('arm')[['success','timeout','fuel']].mean())
