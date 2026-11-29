"""Evidence-first analysis of the paired wind-training study."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .analyze import setup
from .paths import ARTIFACTS_DIR
from .provenance import record_provenance

LABELS={'control':'标准环境继续训练','dr':'随机风继续训练','heuristic':'规则策略'}
COLORS={'control':'#777777','dr':'#376a9c','heuristic':'#b58b4f'}


def paired_interval(data, scenario, metric, samples=5000):
    """Resample training-seed pairs AND shared environment seeds (two-way pairs).

    With only three independent training runs these intervals are exploratory,
    not evidence of a universal guarantee across training randomness.
    """
    subset=data[(data.scenario==scenario)&data.group.isin(['control','dr'])]
    pivot=subset.pivot(index=['training_seed','seed'],columns='group',values=metric)
    if pivot.isna().any().any():
        raise ValueError('Incomplete paired observations')
    difference=(pivot.dr-pivot.control).unstack('seed').to_numpy()
    rng=np.random.default_rng(20261129)
    training=rng.integers(difference.shape[0],size=(samples,difference.shape[0],1))
    environments=rng.integers(difference.shape[1],size=(samples,1,difference.shape[1]))
    draws=difference[training,environments].mean(axis=(1,2))
    return dict(mean_difference=float(difference.mean()),
        paired_bootstrap_ci95=np.quantile(draws,[.025,.975]).tolist(),
        per_training_seed_difference=difference.mean(axis=1).tolist(),
        training_seeds=int(difference.shape[0]),environment_seeds=int(difference.shape[1]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,default=ARTIFACTS_DIR/'wind_study_v1')
    parser.add_argument('--evaluation',type=Path,help='Defaults to STUDY/evaluation')
    parser.add_argument('--output',type=Path,required=True,help='New analysis directory; preserves study evidence')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Analysis output already exists: {args.output}')
    study=args.study
    evaluation=args.evaluation or study/'evaluation'
    if not (evaluation/'completed.json').exists():
        raise ValueError('Evaluation must finish before analysis')
    protocol=json.loads((study/'protocol.json').read_text(encoding='utf-8'))
    data=pd.read_csv(evaluation/'episodes.csv')
    summary=pd.read_csv(evaluation/'summary.csv')
    args.output.mkdir(parents=True,exist_ok=False)
    figures=args.output/'figures'; figures.mkdir()
    inputs={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (study/'protocol.json',evaluation/'episodes.csv',evaluation/'summary.csv',evaluation/'completed.json')}
    captions={}
    setup()
    def finish(fig,name,note=None):
        captions[name]=note
        fig.text(.09,.025,'资料来源：Gymnasium',color='black',fontsize=10)
        if note:
            fig.text(.09,.068,'注：'+note,color='black',fontsize=9)
        fig.tight_layout(rect=(0,.11 if note else .065,1,.97))
        fig.savefig(figures/name,dpi=180)
        plt.close(fig)
    metrics=['mean_return','pad_success','success_rate','fuel_penalty','length',
             'outcome_crashed','outcome_out_of_bounds','outcome_off_pad_landing','outcome_timeout']
    aggregate=[]
    for (group,scenario),frame in summary.groupby(['group','scenario']):
        row=dict(group=group,scenario=scenario,training_runs=len(frame),
                 episodes_per_model=int(frame.n.iloc[0]) if frame.n.nunique()==1 else None,
                 episodes_per_model_min=int(frame.n.min()),episodes_per_model_max=int(frame.n.max()))
        for metric in metrics:
            row[metric]=float(frame[metric].mean())
            row[f'{metric}_sd']=float(frame[metric].std(ddof=1)) if len(frame)>1 else None
        aggregate.append(row)
    pd.DataFrame(aggregate).to_csv(args.output/'aggregate.csv',index=False,encoding='utf-8-sig')
    intervals={scenario:{metric:paired_interval(data,scenario,metric)
               for metric in ('pad_success','total_return','fuel_penalty')}
               for scenario in ['nominal','wind','combined_20_2']}
    analysis=dict(aggregate=aggregate,paired_dr_minus_control=intervals,
        uncertainty='Per-model Wilson intervals: episode uncertainty. Aggregate SD: training-seed variation. '
                    'Bootstrap resamples shared training/environment seed pairs; inspect training_seeds in each interval.',
        evaluation_protocol='All checkpoints selected on validation, before final test. No held-out tuning.')
    (args.output/'analysis.json').write_text(json.dumps(analysis,indent=2,ensure_ascii=False),encoding='utf-8')
    agg=pd.DataFrame(aggregate).set_index(['group','scenario'])
    counts='/'.join(str(int(x)) for x in sorted(summary.n.unique()))
    training_counts={group:summary.loc[summary.group==group,'training_seed'].nunique() for group in ('control','dr')}
    note=f'对照/随机风组各 {training_counts["control"]}/{training_counts["dr"]} 个训练种子；每模型每场景回合数 {counts}，误差线为训练种子标准差。'

    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    for ax,metric,title in zip(axes,['pad_success','mean_return'],['目标区着陆率（%）','原始环境回报']):
        factor=100 if metric=='pad_success' else 1
        for i,group in enumerate(['control','dr','heuristic']):
            frame=agg.loc[group].loc[['nominal','wind']]
            x=np.arange(2)+(i-1)*.24
            ax.bar(x,frame[metric]*factor,width=.24,label=LABELS[group],color=COLORS[group])
            if group!='heuristic':
                ax.errorbar(x,frame[metric]*factor,yerr=frame[metric+'_sd']*factor,fmt='none',ecolor='black',capsize=3)
        ax.set_xticks([0,1],['标准环境','风与湍流（15，1.5）'])
        ax.set_ylabel(title)
        if metric=='pad_success': ax.set_ylim(0,110)
    axes[0].legend(frameon=False,fontsize=9,loc='upper right')
    fig.suptitle('随机风训练的收益与标准环境代价',color='black')
    finish(fig,'main_comparison.png',note)

    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
    for ax,scenarios,strengths,xlabel in [
        (axes[0],['nominal']+[f'wind_only_{w}' for w in (5,10,15,20)],[0,5,10,15,20],'风力强度（湍流为 0）'),
        (axes[1],['nominal']+[f'turbulence_only_{t:g}' for t in (.5,1,1.5,2)],[0,.5,1,1.5,2],'湍流强度（风力为 0）')]:
        for group in ['control','dr','heuristic']:
            frame=agg.loc[group].loc[scenarios]
            values=frame.pad_success.to_numpy()*100
            ax.plot(strengths,values,'o-',label=LABELS[group],color=COLORS[group])
            if group!='heuristic':
                sd=frame.pad_success_sd.to_numpy()*100
                ax.fill_between(strengths,np.clip(values-sd,0,100),np.clip(values+sd,0,100),color=COLORS[group],alpha=.14)
        ax.set(xlabel=xlabel,ylim=(0,105)); ax.set_xticks(strengths)
    axes[0].set_ylabel('目标区着陆率（%）'); axes[1].legend(frameon=False,fontsize=9)
    fig.suptitle('风力与湍流分别增大时的着陆表现',color='black')
    finish(fig,'strength_sweep.png',f'阴影为跨训练种子标准差；每模型每场景 {counts} 回合，0 点使用无风环境。')

    fig,ax=plt.subplots(figsize=(9,5))
    outcomes=[('outcome_pad_landing','目标区着陆','#376a9c'),('outcome_off_pad_landing','目标区外停稳','#89a6bd'),
              ('outcome_crashed','机体碰撞','#bd776c'),('outcome_out_of_bounds','水平越界','#b58b4f'),
              ('outcome_timeout','超时','#bcbcbc'),('outcome_other','其他','#dddddd')]
    labels=[]; frames=[]
    for group in ['control','dr','heuristic']:
        frame=summary[(summary.group==group)&(summary.scenario=='wind')]
        frames.append(frame); labels.append(LABELS[group])
    bottom=np.zeros(len(frames))
    for key,label,color in outcomes:
        values=np.array([f[key].mean()*100 for f in frames])
        if values.sum()==0: continue
        ax.bar(np.arange(len(frames)),values,bottom=bottom,label=label,color=color,width=.55)
        bottom+=values
    ax.set_xticks(range(len(frames)),labels)
    ax.set(title='风与湍流场景的回合结局',ylabel='回合比例（%）',ylim=(0,100))
    ax.legend(frameon=False,ncol=3,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.08))
    finish(fig,'failure_modes.png','结局互斥；目标区外停稳包括未同时满足平台中心位置与双腿触地的稳定着陆。')

    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,group in zip(axes,['control','dr']):
        for seed in protocol['train_seeds']:
            validation_path=study/'runs'/f'{group}_seed{seed}'/'validation.csv'
            inputs[str(validation_path.resolve())]=hashlib.sha256(validation_path.read_bytes()).hexdigest()
            validation=pd.read_csv(validation_path)
            ax.plot(validation.timesteps/1000,validation.mean_return,label=f'seed {seed}')
        ax.set(xlabel='新增环境交互步数（千步）'); ax.legend(frameon=False,fontsize=9,loc='lower right')
        ax.text(.04,.96,LABELS[group],transform=ax.transAxes,color='black',va='top')
    axes[0].set_ylabel('验证平均原始回报')
    fig.suptitle('相同起点和预算下的验证曲线',color='black')
    validation_n=len(protocol['validation']['seeds'])*len(protocol['validation']['scenarios'])
    finish(fig,'validation_curve.png',f'每次 {validation_n} 个验证回合，标准环境与风场景等权；所有点均在参数更新后计算。')

    record_provenance(args.output)
    (args.output/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf-8')
    (args.output/'captions.json').write_text(json.dumps(captions,indent=2,ensure_ascii=False),encoding='utf-8')
    (args.output/'completed.json').write_text(json.dumps(dict(figures=list(captions))),encoding='utf-8')

    # A compact machine-readable digest is used by README updates and reviewers.
    print(json.dumps({'primary':intervals['wind'],'nominal':intervals['nominal']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
