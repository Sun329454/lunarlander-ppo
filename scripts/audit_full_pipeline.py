"""Independent budget, split, lineage and fitted-observer checks."""
import argparse
import hashlib
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

from lunarlander.study_full_pipeline import read,write,verify_sources,audit_training,stage_model,sha


def audit(out):
    out=Path(out);p=verify_sources(out);base=audit_training(out,calibrated=True)
    ranges={}
    for i,spec in enumerate(p['stages']):
        count=p['validation']['stage_episodes'][i]
        start=p['validation']['stage_starts'][spec['name']]
        if count:ranges[spec['name']]=set(range(start,start+count))
    c=p['calibration'];t=p['final_test']
    ranges.update(calibration=set(range(c['start'],c['start']+c['count'])),
        calibration_validation=set(range(c['validation_start'],c['validation_start']+c['validation_count'])),
        test=set(range(t['start'],t['start']+t['count'])))
    for a in ranges:
        for b in ranges:
            if a!=b and ranges[a]&ranges[b]:raise ValueError(f'Overlapping split: {a}, {b}')
    weights={};observer={};selected=[]
    for seed in p['training_seeds']:
        weights[seed]={}
        for i,spec in enumerate(p['stages']):
            folder=out/f'seed{seed}'/spec['name'];cfg=read(folder/'config.json')
            for key,expected in [('n_envs',16),('n_steps',1024),('batch_size',64),('n_epochs',4)]:
                if cfg[key]!=expected:raise ValueError(f'PPO setting mismatch: {seed} {spec["name"]} {key}')
            if i<5:
                for key,expected in [('environment_version',spec['environment']),('reward_version',spec['reward']),('domain',spec['domain'])]:
                    if cfg[key]!=expected:raise ValueError(f'Training environment mismatch: {seed} {spec["name"]}')
                if cfg['validation_seeds']!=sorted(ranges[spec['name']]):raise ValueError('Validation range mismatch')
            with zipfile.ZipFile(stage_model(out,seed,spec['name'])) as z:
                weights[seed][spec['name']]=hashlib.sha256(z.read('policy.pth')).hexdigest()
            if spec['checkpoint']=='best':
                checkpoint=read(folder/'best_checkpoint.json')
            else:
                checkpoint=dict(timesteps=read(folder/'completed.json')['actual_steps'])
                if (folder/'validation.csv').exists():
                    history=pd.read_csv(folder/'validation.csv')
                    row=history[history.timesteps==checkpoint['timesteps']]
                    if len(row)!=1:raise ValueError('Missing final-checkpoint validation')
                    checkpoint.update(row.iloc[0].to_dict())
            selected.append(dict(model=seed,stage=spec['name'],checkpoint=spec['checkpoint'],
                selected_step=int(checkpoint['timesteps']),nominal_validation=checkpoint.get('nominal_physical_pad'),
                wind_validation=checkpoint.get('wind_mean_physical_pad')))
        folder=out/f'seed{seed}'/'calibration';fit=dict(np.load(folder/'estimator.npz'))
        training=dict(np.load(folder/'training_fit.npz'))
        if fit['dynamics'].shape!=(24,2) or fit['scale'].shape!=(3,2):raise ValueError('Wrong calibration dimensions')
        if not all(np.isfinite(v).all() for v in fit.values()):raise ValueError('Nonfinite fitted observer')
        rank=int(np.linalg.matrix_rank(training['residual_basis']))
        if rank!=3:raise ValueError('Calibration basis rank deficient')
        d=pd.read_csv(folder/'validation.csv')
        observer[seed]=dict(estimator_sha256=sha(folder/'estimator.npz'),basis_rank=rank,
            held_out_windows=len(d),force_rmse=float(np.sqrt(((d.force_est-d.force_true)**2).mean())),
            torque_rmse=float(np.sqrt(((d.torque_est-d.torque_true)**2).mean())))
    for spec in p['stages']:
        if len({weights[s][spec['name']] for s in weights})!=len(weights):raise ValueError('Duplicate policies across independent seeds')
    if len({v['estimator_sha256'] for v in observer.values()})!=len(observer):raise ValueError('Shared observer instead of independently fitted observers')
    pd.DataFrame(selected).to_csv(out/'stage_validation_summary.csv',index=False)
    result=dict(passed=True,seeds=p['training_seeds'],total_steps=base['total_training_steps'],
        seed_local_lineage=True,random_starts=True,disjoint_splits={k:[min(v),max(v)] for k,v in ranges.items()},
        unique_policy_weights=weights,observers=observer)
    write(out/'independent_audit.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args()
    r=audit(a.study);print(f'Independent full-pipeline audit passed: {len(r["seeds"])} seeds, {r["total_steps"]:,} steps.')


if __name__=='__main__':main()
