"""Describe first-on-pad outcomes of the released controller in the 20/2 grid."""
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent
data = pd.read_csv(base.parents[1]/'artifacts/control_benchmark_v3/test.csv')
strong = data.query("arm == 'force_settle' and wind == 20 and turb == 2").copy()
assert len(strong) == 500 and not strong.duplicated(['model','seed']).any()
first = strong.query('first_pad == 1').copy()
failed = first.query('success == 0')
assert len(first) == 291 and len(failed) == 95
first['air_again'] = first.post_air_steps > 0
fields = ['first_vx','first_vy','first_angle','first_omega','post_peak_angle','post_peak_omega','post_air_steps']
for col in ['first_vx','first_angle','first_omega']:
    first[col] = first[col].abs()
cols = fields+['air_again','gate_entries','gate_releases']
med = first.groupby(['model','success'])[cols].median()
med.to_csv(base/'touchdown_model_medians.csv')
first.groupby('success')[fields].quantile([.25,.5,.75]).to_csv(base/'touchdown_quartiles.csv')
rows = []
for seed,g in first.groupby('model'):
    rows.append(dict(model=seed,first_on_pad=len(g),settled=int(g.success.sum()),failed=int((1-g.success).sum()),
        conditional_success=g.success.mean(),fail_reair=int(g.query('success==0').air_again.sum()),
        success_reair=int(g.query('success==1').air_again.sum())))
pd.DataFrame(rows).to_csv(base/'touchdown_by_model.csv',index=False)
strong.to_csv(base/'touchdown_cases.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
print(first.groupby('success')[fields].median().T)
print('median failure minus success by model')
print((med.xs(0,level='success')-med.xs(1,level='success'))[fields])
print('gate and outcome flags')
for outcome,g in first.groupby('success'):
    print(outcome,len(g),{k:int((g[k]>0).sum()) for k in ['air_again','crashed','off_pad','timeout','out_of_bounds','gate_entries','gate_releases']})
