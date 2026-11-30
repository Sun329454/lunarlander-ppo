"""Immutable failure tables and paired trajectories for P1-A developer data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .provenance import record_provenance
from .paths import ROOT
from .diagnose import stable_failure_reason

REASONS=['pad_landing','center_outside_only','center_inside_missing_contact',
         'center_outside_missing_contact','crashed','out_of_bounds','timeout','other']


def failure_tables(data):
    rows=[]
    for keys,frame in data.groupby(['group','scenario'],sort=True):
        group,scenario=keys
        stable_nonpad=frame[(frame.success==1)&(frame.pad_success==0)]
        labels=frame.stable_failure_reason.where(frame.success==1,frame.outcome)
        for reason in REASONS:
            n=int((labels==reason).sum())
            rows.append(dict(group=group,scenario=scenario,reason=reason,n=n,total=len(frame),
                rate=n/len(frame),stable_nonpad_n=len(stable_nonpad),
                fraction_of_stable_nonpad=n/len(stable_nonpad)
                if reason.startswith('center_') and len(stable_nonpad) else None))
    return pd.DataFrame(rows)


def behavioral_table(data):
    rows=[]
    fields=['length','fuel_penalty','main_duty','side_duty','engine_duty','action_switch_rate',
            'airborne_after_contact','post_contact_steps','final_outside_distance_m',
            'low_altitude_mean_abs_vx','low_altitude_mean_abs_angle','low_altitude_mean_abs_pad_offset',
            'first_contact_vx','first_contact_vy','first_contact_angle']
    for (group,scenario),frame in data.groupby(['group','scenario'],sort=True):
        for name,subset in [('all',frame),('pad_landing',frame[frame.pad_success==1]),
                            ('stable_nonpad',frame[(frame.success==1)&(frame.pad_success==0)]),
                            ('crashed',frame[frame.crashed==1])]:
            if subset.empty:
                continue
            contacted=subset[subset.first_contact_step.notna()]
            row=dict(group=group,scenario=scenario,outcome_subset=name,n=len(subset),
                     low_altitude_covered_n=int((subset.low_altitude_n>0).sum()),
                     contact_n=len(contacted),
                     any_liftoff_episode_rate=float((subset.airborne_after_contact>0).mean()),
                     contact_conditioned_liftoff_rate=float((contacted.airborne_after_contact>0).mean())
                     if len(contacted) else None)
            for field in fields:
                values=subset[field].dropna()
                if field.startswith('first_contact_'):
                    values=values.abs()
                row[f'{field}_mean']=float(values.mean()) if len(values) else None
                row[f'{field}_median']=float(values.median()) if len(values) else None
            rows.append(row)
    return pd.DataFrame(rows)


def pair_episodes(data):
    keys=['training_seed','scenario','seed']
    left=data[data.group=='control'].set_index(keys)
    right=data[data.group=='dr'].set_index(keys)
    if not left.index.is_unique or not right.index.is_unique or set(left.index)!=set(right.index):
        raise ValueError('Diagnostics require complete, unique control/DR pairs')
    return left.add_prefix('control_').join(right.add_prefix('dr_')).reset_index().sort_values(keys)


def select_cases(pairs):
    definitions=[('dr_improves_pad','wind',(pairs.control_pad_success==0)&(pairs.dr_pad_success==1)),
        ('dr_regresses_pad','wind',(pairs.control_pad_success==1)&(pairs.dr_pad_success==0)),
        ('both_stable_nonpad','wind',(pairs.control_success==1)&(pairs.dr_success==1)&
         (pairs.control_pad_success==0)&(pairs.dr_pad_success==0)),
        ('both_stable_nonpad_strong_wind','wind_only_20',(pairs.control_success==1)&(pairs.dr_success==1)&
         (pairs.control_pad_success==0)&(pairs.dr_pad_success==0))]
    result=[]
    for name,scenario,condition in definitions:
        candidates=pairs[(pairs.scenario==scenario)&condition].sort_values(['training_seed','seed'])
        case=dict(category=name,scenario=scenario,candidates=len(candidates),
                  selection='first by training_seed then developer episode seed',selected=None)
        if len(candidates):
            row=candidates.iloc[0]
            case['selected']=dict(training_seed=int(row.training_seed),seed=int(row.seed),
                control_trace=row.control_trace_file,dr_trace=row.dr_trace_file,
                control_reason=row.control_stable_failure_reason,dr_reason=row.dr_stable_failure_reason,
                control_outcome=row.control_outcome,dr_outcome=row.dr_outcome)
        result.append(case)
    return result


def paired_summary(pairs):
    rows=[]
    for (training_seed,scenario),frame in pairs.groupby(['training_seed','scenario']):
        rows.append(dict(training_seed=int(training_seed),scenario=scenario,n=len(frame),
            control_pad_rate=float(frame.control_pad_success.mean()),dr_pad_rate=float(frame.dr_pad_success.mean()),
            improved_n=int(((frame.control_pad_success==0)&(frame.dr_pad_success==1)).sum()),
            regressed_n=int(((frame.control_pad_success==1)&(frame.dr_pad_success==0)).sum())))
    return pd.DataFrame(rows)


def audit(data,protocol,evidence):
    expected={(spec['name'],scenario,seed) for spec in protocol['models']
              for scenario in protocol['scenarios'] for seed in protocol['episode_seeds']}
    actual=set(data[['policy','scenario','seed']].itertuples(index=False,name=None))
    if actual!=expected or len(data)!=len(expected):
        raise ValueError('Incomplete or duplicated diagnostic matrix')
    for spec in protocol['models']:
        frame=data[data.policy==spec['name']]
        if set(frame.group)!={spec['group']} or set(frame.training_seed)!={spec['training_seed']}:
            raise ValueError('Model group/training seed mapping mismatch')
    for spec in protocol['models']:
        path=ROOT/spec['model_relative_to_repo'] if spec.get('model_relative_to_repo') else Path(spec['model'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['model_sha256']:
            raise ValueError('Diagnostic model hash mismatch')
    provenance=json.loads((evidence/'provenance.json').read_text())
    for name,digest in provenance['source_sha256'].items():
        snapshot=(evidence/'source'/name).resolve()
        if not snapshot.is_relative_to((evidence/'source').resolve()) or hashlib.sha256(snapshot.read_bytes()).hexdigest()!=digest:
            raise ValueError('Source snapshot hash mismatch')
    hashes={}
    for row in data.itertuples():
        path=(evidence/row.trace_file).resolve()
        if not path.is_relative_to(evidence.resolve()):
            raise ValueError('Trace path escapes diagnostic directory')
        trace=pd.read_csv(path)
        if len(trace)!=row.length or not np.isclose(trace.reward.sum(),row.total_return):
            raise ValueError('Trace length/reward mismatch')
        if not np.isclose(.3*(trace.action==2).sum()+.03*trace.action.isin([1,3]).sum(),row.fuel_penalty):
            raise ValueError('Trace engine accounting mismatch')
        if bool(row.pad_success)!=bool(row.success and row.center_in_pad and row.both_legs_contact):
            raise ValueError('Pad criterion mismatch')
        final=trace.iloc[-1]
        if bool(row.center_in_pad)!=bool(final.pad_left_m<=final.world_x_m<=final.pad_right_m):
            raise ValueError('Center geometry mismatch')
        if bool(row.both_legs_contact)!=bool(final.left_contact and final.right_contact):
            raise ValueError('Leg contact mismatch')
        reason=stable_failure_reason(bool(row.success),bool(row.center_in_pad),bool(row.both_legs_contact))
        if reason!=row.stable_failure_reason:
            raise ValueError('Stable failure label mismatch')
        limit=row.first_contact_step if pd.notna(row.first_contact_step) else len(trace)+1
        low=trace[(trace.step<limit)&trace.y.between(0,0.3)]
        if len(low)!=row.low_altitude_n:
            raise ValueError('Low-altitude coverage mismatch')
        for field,column in [('low_altitude_mean_abs_vx','vx'),('low_altitude_mean_abs_angle','angle'),
                             ('low_altitude_mean_abs_pad_offset','pad_offset')]:
            expected_mean=low[column].abs().mean()
            if len(low) and not np.isclose(getattr(row,field),expected_mean):
                raise ValueError('Low-altitude summary mismatch')
        hashes[row.trace_file]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(passed=True,episodes=len(data),trace_files=len(hashes),trace_sha256=hashes,
                checks=['complete paired matrix','model group/training seed mapping','frozen model hashes','source snapshot hashes',
                        'trace length and original return','engine accounting',
                        'center/contact pad criterion','trace geometry and contacts','pre-contact low-altitude summaries'])


def plot_cases(cases,evidence,figures):
    for case in cases:
        selected=case['selected']
        if selected is None:
            continue
        fig,axes=plt.subplots(4,1,figsize=(10,9),sharex=True)
        for group,color in [('control','#777777'),('dr','#376a9c')]:
            trace=pd.read_csv(evidence/selected[f'{group}_trace'])
            time=trace.step/50
            axes[0].plot(time,trace.pad_offset,label=group,color=color)
            axes[1].plot(time,trace.vx,label=group,color=color)
            axes[2].plot(time,trace.angle,label=group,color=color)
            axes[3].step(time,trace.action+(0.08 if group=='dr' else -0.08),where='post',
                         label=group,color=color,alpha=.8,lw=.7)
            contact=trace[(trace.left_contact>0)|(trace.right_contact>0)]
            if len(contact):
                for ax in axes:
                    ax.axvline(contact.iloc[0].step/50,color=color,ls=':',lw=.8)
        axes[0].axhspan(-1,1,color='#b6c8b4',alpha=.3,label='center inside pad')
        for ax in axes:
            ax.grid(alpha=.15)
        axes[0].legend(ncol=3,fontsize=9)
        axes[0].set_ylabel('Pad offset / half width')
        axes[1].set_ylabel('vx (scaled)')
        axes[2].set_ylabel('Angle (rad)')
        axes[3].set(ylabel='Action',xlabel='Time (seconds)',yticks=[0,1,2,3],
                    yticklabels=['off','left','main','right'])
        fig.suptitle(f'{case["category"]}: training {selected["training_seed"]}, episode {selected["seed"]}\n'
                     f'control: {selected["control_reason"]} / {selected["control_outcome"]}; '
                     f'DR: {selected["dr_reason"]} / {selected["dr_outcome"]}',fontsize=10)
        fig.tight_layout(rect=(0,0,1,.94))
        fig.savefig(figures/f'{case["category"]}.png',dpi=150)
        plt.close(fig)


def contact_sensitivity(data,folder,output,figures):
    """Reclassify identical trajectories for measurement sensitivity only."""
    contacts=pd.read_csv(folder/'episodes.csv')
    metadata=json.loads((folder/'protocol.json').read_text())
    if hashlib.sha256((folder/'gymnasium_lunar_lander.py').read_bytes()).hexdigest()!=metadata['environment_source_sha256']:
        raise ValueError('Installed environment source snapshot changed')
    merged=contacts.merge(data[['policy','scenario','seed','first_contact_step']],
                          on=['policy','scenario','seed'],validate='one_to_one')
    if len(merged)!=len(data) or len(contacts)!=len(data):
        raise ValueError('Contact audit is incomplete')
    if not contacts.replay_matches_original.all():
        raise ValueError('Contact audit replay did not match original')
    timing_same=(merged.first_contact_step.fillna(-1)==merged.first_physical_contact_step.fillna(-1))
    checks=dict(episodes=len(merged),matching_first_contact_timings=int(timing_same.sum()),
                physical_earlier_n=int((merged.first_physical_contact_step<merged.first_contact_step).sum()))
    (output/'contact_checks.json').write_text(json.dumps(checks,indent=2))
    audit_metadata=json.loads((folder/'audit.json').read_text())
    if audit_metadata['episodes']!=len(data):
        raise ValueError('Contact audit count mismatch')
    for name,digest in audit_metadata['trace_sha256'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Contact trace hash mismatch')
    rows=[]
    for (group,scenario),part in contacts.groupby(['group','scenario']):
        rows.append(dict(group=group,scenario=scenario,n=len(part),
            original_pad_n=int(part.pad_success.sum()),shadow_pad_n=int(part.shadow_pad_success.sum()),
            flag_liftoffs_mean=float(part.observation_liftoffs.mean()),
            physical_liftoffs_mean=float(part.physical_liftoffs.mean())))
    summary=pd.DataFrame(rows)
    summary.to_csv(output/'contact_sensitivity.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),sharey=True)
    for ax,scenario in zip(axes,['nominal','wind','wind_only_20']):
        frame=summary[summary.scenario==scenario].set_index('group').loc[['control','dr']]
        for i,(field,label,color) in enumerate([('original_pad_n','Original flag criterion','#777777'),
                ('shadow_pad_n','Shadow touching-contact criterion','#376a9c')]):
            values=frame[field]/frame.n*100
            x=np.arange(2)-.18+i*.36
            ax.bar(x,values,width=.34,label=label,color=color)
            for position,value in zip(x,values):
                ax.text(position,value+1,f'{value:.1f}',ha='center',fontsize=9)
        ax.set(xticks=[0,1],xticklabels=['control','DR'],title=scenario,ylim=(0,110))
    axes[0].set_ylabel('Developer episodes (%)')
    fig.suptitle('Same trajectories, two contact definitions (no policy or environment changes)',fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.93)); fig.savefig(figures/'contact_metric_sensitivity.png',dpi=150); plt.close(fig)
    return metadata


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--diagnosis',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--contact-audit',type=Path,help='Optional completed read-only Box2D contact audit')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not (args.diagnosis/'completed.json').exists():
        raise ValueError('Diagnostic collection has not completed')
    if args.contact_audit and not (args.contact_audit/'completed.json').exists():
        raise ValueError('Contact audit has not completed')
    protocol=json.loads((args.diagnosis/'protocol.json').read_text())
    data=pd.read_csv(args.diagnosis/'episodes.csv')
    pairs=pair_episodes(data)
    audit_result=audit(data,protocol,args.diagnosis)
    args.output.mkdir(parents=True,exist_ok=False)
    figures=args.output/'figures'; figures.mkdir()
    failures=failure_tables(data)
    behavior=behavioral_table(data)
    per_seed=data.groupby(['policy','group','training_seed','scenario','stable_failure_reason']).size().reset_index(name='n')
    failures.to_csv(args.output/'failure_reasons.csv',index=False)
    per_seed.to_csv(args.output/'failure_reasons_per_seed.csv',index=False)
    behavior.to_csv(args.output/'behavior.csv',index=False)
    paired_summary(pairs).to_csv(args.output/'paired_summary.csv',index=False)
    cases=select_cases(pairs)
    (args.output/'cases.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
    (args.output/'audit.json').write_text(json.dumps(audit_result,indent=2),encoding='utf-8')
    record_provenance(args.output)
    inputs={name:hashlib.sha256((args.diagnosis/name).read_bytes()).hexdigest()
            for name in ('protocol.json','episodes.csv','completed.json','provenance.json')}
    (args.output/'inputs.json').write_text(json.dumps(dict(diagnosis=str(args.diagnosis.resolve()),sha256=inputs),indent=2))
    # English plot labels avoid depending on unavailable Windows Chinese fonts.
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13,5),sharey=True)
    colors=['#6d8a6b','#d4a574','#b095bd','#a37046','#bd776c','#555555','#bcbcbc','#eeeeee']
    for ax,scenario in zip(axes,protocol['scenarios']):
        bottom=np.zeros(2)
        for reason,color in zip(REASONS,colors):
            frame=failures[(failures.scenario==scenario)&(failures.reason==reason)].set_index('group')
            values=frame.loc[['control','dr'],'rate'].to_numpy()*100
            ax.bar([0,1],values,bottom=bottom,label=reason,color=color)
            bottom+=values
        ax.set(xticks=[0,1],xticklabels=['control','DR'],title=scenario,ylim=(0,100))
    axes[0].set_ylabel('Developer episodes (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
    fig.tight_layout(rect=(0,.12,1,1)); fig.savefig(figures/'failure_composition.png',dpi=150); plt.close(fig)
    plot_cases(cases,args.diagnosis,figures)
    terminal=[]
    for (group,scenario,reason),frame in data[data.success==1].groupby(['group','scenario','stable_failure_reason']):
        contact_count=frame.final_left_contact+frame.final_right_contact
        terminal.append(dict(group=group,scenario=scenario,reason=reason,n=len(frame),
            no_leg_flags_n=int((contact_count==0).sum()),one_leg_flag_n=int((contact_count==1).sum()),
            both_leg_flags_n=int((contact_count==2).sum()),
            median_abs_final_pad_offset=float(frame.final_pad_offset.abs().median()),
            median_abs_final_angle=float(frame.final_angle.abs().median())))
    pd.DataFrame(terminal).to_csv(args.output/'terminal_geometry.csv',index=False)
    if args.contact_audit:
        metadata=contact_sensitivity(data,args.contact_audit,args.output,figures)
        if metadata['source_diagnosis_sha256']!=inputs['episodes.csv']:
            raise ValueError('Contact audit used a different diagnostic dataset')
        (args.output/'contact_inputs.json').write_text(json.dumps({name:
            hashlib.sha256((args.contact_audit/name).read_bytes()).hexdigest()
            for name in ('protocol.json','episodes.csv','audit.json','completed.json')},indent=2))
    (args.output/'completed.json').write_text(json.dumps(dict(episodes=len(data),paired_episodes=len(pairs),
        figures=[p.name for p in sorted(figures.glob('*.png'))])),encoding='utf-8')
    print(f'Validated {len(data)} episodes and {len(pairs)} pairs; analysis: {args.output}',flush=True)


if __name__=='__main__':
    main()
