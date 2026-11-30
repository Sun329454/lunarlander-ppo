"""Audit the frozen P1-B study and report paired physical-contact outcomes."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .analyze_wind import paired_interval
from .paths import ROOT
from .provenance import record_provenance
from .study_p1b import sha
from .stratified import selection_key
from .evaluate import summarize,wilson


def summarize_evidence(data):
    rows=data.astype(object).where(pd.notna(data),None).to_dict('records')
    entries=summarize(rows)
    for entry in entries:
        frame=data[(data.policy==entry['policy'])&(data.scenario==entry['scenario'])]
        for metric in ('physical_pad_success','stable_center_outside','center_in_pad'):
            entry[metric]=float(frame[metric].mean())
        entry['physical_pad_ci_low'],entry['physical_pad_ci_high']=wilson(int(frame.physical_pad_success.sum()),len(frame))
    return pd.DataFrame(entries)


def verify_training(study):
    protocol=json.loads((study/'protocol.json').read_text())
    settings={}; category_rows=[]
    for spec in protocol['policies']:
        folder=study/'runs'/spec['name']
        config=json.loads((folder/'config.json').read_text())
        completed=json.loads((folder/'completed.json').read_text())
        initial=protocol['initialization'][str(spec['training_seed'])]
        assert sha(ROOT/initial['path'])==config['initialization_sha256']==initial['sha256']
        assert config['study_protocol_sha256']==sha(study/'protocol.json')
        assert completed['actual_steps']==protocol['additional_steps_per_run']
        assert completed['total_steps_including_initial']==config['initial_model_timesteps']+completed['actual_steps']
        assert completed['n_updates']==config['initial_updates']+completed['actual_steps']//(16*config['algorithm']['n_steps'])*config['algorithm']['n_epochs']
        assert completed['best_sha256']==sha(folder/'best_model.zip')
        assert completed['final_sha256']==sha(folder/'final_model.zip')
        settings[(spec['group'],spec['training_seed'])]=config
        validation=pd.read_csv(folder/'validation.csv')
        assert set(validation.phase)=={'post_update'}
        assert int(validation.iloc[-1].timesteps)==completed['actual_steps']
        keys=[]
        for row in validation.itertuples():
            evidence=pd.read_csv(folder/f'validation_{row.timesteps}_post_update.csv')
            val=protocol['validation']; n=val['episodes_per_scenario']
            assert len(evidence)==n*len(val['scenarios'])
            assert set(evidence.scenario)==set(val['scenarios'])
            for _,part in evidence.groupby('scenario'):
                assert set(part.seed)==set(range(val['seed_start'],val['seed_start']+n))
            nominal=float(evidence[evidence.scenario=='nominal'].physical_pad_success.mean())
            wind=float(evidence[evidence.scenario!='nominal'].physical_pad_success.mean())
            key=selection_key(nominal,wind,float(evidence.total_return.mean()))
            stored=tuple(ast.literal_eval(row.selection_key))
            np.testing.assert_allclose(key,stored,rtol=0,atol=1e-10)
            keys.append(stored)
        winner=max(range(len(keys)),key=lambda index:keys[index])
        best=json.loads((folder/'best_checkpoint.json').read_text())
        assert best['timesteps']==int(validation.iloc[winner].timesteps)
        assert tuple(best['selection_key'])==keys[winner]
        monitors=pd.concat([pd.read_csv(path,skiprows=1) for path in sorted((folder/'monitor').glob('*.csv'))],ignore_index=True)
        expected={'nominal','combined'} if spec['group']=='uniform' else {'nominal','pure_wind','pure_turbulence','combined'}
        assert set(monitors.wind_category)<=expected
        if len(monitors)>100:
            assert set(monitors.wind_category)==expected
        for category,part in monitors.groupby('wind_category'):
            if category in ('nominal','pure_turbulence'):
                assert (part.wind_power==0).all()
            if category in ('nominal','pure_wind'):
                assert (part.turbulence_power==0).all()
            assert part.wind_power.between(0,20).all() and part.turbulence_power.between(0,2).all()
            category_rows.append(dict(policy=spec['name'],category=category,episodes=len(part),fraction=len(part)/len(monitors)))
    for seed in protocol['train_seeds']:
        a,b=[settings[(group,seed)] for group in ('uniform','stratified')]
        for key in ('initialization_sha256','initial_model_timesteps','initial_updates','algorithm',
                    'validation','requested_steps','n_envs','policy_net_arch'):
            assert a[key]==b[key],key
    source=json.loads((study/'provenance.json').read_text())
    for name,digest in source['source_sha256'].items():
        assert sha(study/'source'/name)==digest
    return category_rows


def verify_evaluation(study,data):
    protocol=json.loads((study/'protocol.json').read_text()); test=protocol['final_test']
    lock=json.loads((study/'evaluation'/'selection_lock.json').read_text())
    assert lock['protocol_sha256']==sha(study/'protocol.json')
    assert lock['selection_frozen_before_test']
    expected={(spec['name'],scenario,seed) for spec in lock['policies'] for scenario in test['scenarios']
              for seed in range(test['seed_start'],test['seed_start']+test['episodes'])}
    assert not data.duplicated(['policy','scenario','seed']).any()
    assert set(data[['policy','scenario','seed']].itertuples(index=False,name=None))==expected
    for spec in lock['policies']:
        part=data[data.policy==spec['name']]
        assert set(part.group)=={spec['group']}
        if spec['kind']=='ppo':
            assert sha(study/spec['model'])==spec['model_sha256']
            assert set(part.training_seed)=={spec['training_seed']}
    physical=(data.success==1)&(data.center_in_pad==1)&(data.physical_left_contacts>0)&(data.physical_right_contacts>0)
    assert (physical==data.physical_pad_success.astype(bool)).all()
    assert not set(data.seed).intersection(range(protocol['validation']['seed_start'],
        protocol['validation']['seed_start']+protocol['validation']['episodes_per_scenario']))
    assert np.allclose(data.fuel_penalty,.3*data.main_steps+.03*data.side_steps)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not (args.study/'evaluation'/'completed.json').exists():
        raise ValueError('Evaluation incomplete')
    categories=verify_training(args.study)
    data=pd.read_csv(args.study/'evaluation'/'episodes.csv')
    verify_evaluation(args.study,data)
    # The validated episode evidence is authoritative, never a potentially stale summary.
    summary=summarize_evidence(data)
    args.output.mkdir(parents=True,exist_ok=False)
    record_provenance(args.output)
    pd.DataFrame(categories).to_csv(args.output/'sampled_categories.csv',index=False)
    summary.to_csv(args.output/'summary_from_episodes.csv',index=False)
    metrics=['physical_pad_success','pad_success','success_rate','mean_return','crashed','stable_center_outside','fuel_penalty','length']
    aggregate=[]
    for (group,scenario),frame in summary.groupby(['group','scenario']):
        row=dict(group=group,scenario=scenario,training_runs=len(frame),episodes_per_model=int(frame.n.iloc[0]))
        for metric in metrics:
            row[metric]=float(frame[metric].mean())
            row[metric+'_sd']=float(frame[metric].std(ddof=1)) if len(frame)>1 else None
        aggregate.append(row)
    pd.DataFrame(aggregate).to_csv(args.output/'aggregate.csv',index=False)
    mapped=data.copy(); mapped['group']=mapped.group.replace({'uniform':'control','stratified':'dr'})
    intervals={scenario:{metric:paired_interval(mapped,scenario,metric) for metric in
                ('physical_pad_success','pad_success','total_return','fuel_penalty','stable_center_outside')}
               for scenario in ('nominal','wind','wind_only_20')}
    primary=intervals['wind']['physical_pad_success']; nominal=intervals['nominal']['physical_pad_success']
    positive=sum(value>0 for value in primary['per_training_seed_difference'])
    acceptance=dict(primary_gain_pp=primary['mean_difference']*100,nominal_delta_pp=nominal['mean_difference']*100,
        positive_training_pairs=positive,
        target_met=bool(primary['mean_difference']>=.05 and nominal['mean_difference']>=-.03 and positive>=2),
        interpretation='Prespecified engineering target; does not establish universal benefit with three training seeds')
    result=dict(paired_stratified_minus_uniform=intervals,engineering_acceptance=acceptance)
    (args.output/'analysis.json').write_text(json.dumps(result,indent=2))
    figures=args.output/'figures'; figures.mkdir()
    agg=pd.DataFrame(aggregate).set_index(['group','scenario'])
    fig,axes=plt.subplots(1,3,figsize=(12,4.5))
    scenes=['nominal','wind','wind_only_20']
    for ax,metric,title,factor in zip(axes,['physical_pad_success','stable_center_outside','fuel_penalty'],
            ['Physical-contact pad rate (%)','Stable center outside pad (%)','Engine command cost proxy'],[100,100,1]):
        for i,group in enumerate(['uniform','stratified']):
            frame=agg.loc[group].loc[scenes]; x=np.arange(3)+(i-.5)*.36
            ax.bar(x,frame[metric]*factor,width=.35,label=group,color=['#777777','#376a9c'][i])
            if frame[metric+'_sd'].notna().any():
                ax.errorbar(x,frame[metric]*factor,yerr=frame[metric+'_sd']*factor,fmt='none',ecolor='black',capsize=3)
        ax.set_xticks(range(3),['nominal','wind15+t1.5','pure wind20'],rotation=12)
        ax.set_title(title,fontsize=10)
    axes[0].legend(frameon=False)
    fig.suptitle('P1-B: same PPO budget, different training distributions (error bars: training-seed SD)',fontsize=11)
    fig.tight_layout(); fig.savefig(figures/'comparison.png',dpi=150); plt.close(fig)
    audit=dict(passed=True,training_runs=int(summary.loc[summary.group!='heuristic','policy'].nunique()),episodes=len(data),
        protocol_sha256=sha(args.study/'protocol.json'),episodes_sha256=sha(args.study/'evaluation'/'episodes.csv'),
        checks=['same initialization/optimizer and budget','post-update validation selection','frozen model hashes',
                'complete new test matrix','physical/legacy metric accounting','actual environment categories','source snapshots'])
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2))
    (args.output/'completed.json').write_text(json.dumps(dict(episodes=len(data),passed=True)))
    print(json.dumps(acceptance,indent=2),flush=True)


if __name__=='__main__':
    main()
