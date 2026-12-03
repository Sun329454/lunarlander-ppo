"""Regenerate figures and paired statistics from the saved episode-level evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from .paths import RUNS_DIR, RESULTS_DIR, DEMOS_DIR
from .provenance import record_provenance
from .common import SCENARIOS

LABELS={'random':'随机策略','heuristic':'规则策略','ppo_seed42':'PPO 42','ppo_seed43':'PPO 43',
        'ppo_seed44':'PPO 44','ppo_noentropy_seed42':'PPO 无熵奖励'}

def setup():
    for p in ['C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/simhei.ttf']:
        from pathlib import Path
        if Path(p).exists(): font_manager.fontManager.addfont(p)
    plt.rcParams.update({'font.family':['Arial','SimHei'],'font.size':11,'axes.unicode_minus':False,
        'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black','xtick.color':'black',
        'ytick.color':'black','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})

def finish(fig,name,note=None,*,output):
    fig.text(.1,.025,'资料来源：Gymnasium',ha='left',color='black',fontsize=10)
    if note: fig.text(.1,.065,'注：'+note,ha='left',color='black',fontsize=9)
    fig.tight_layout(rect=(0,.1 if note else .07,1,.96))
    fig.savefig(output/name,dpi=180)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=RESULTS_DIR)
    parser.add_argument('--runs',type=Path,default=RUNS_DIR)
    parser.add_argument('--demos',type=Path,default=DEMOS_DIR)
    parser.add_argument('--output',type=Path,required=True,help='New analysis directory; never overwrites inputs')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Analysis output already exists: {args.output}')
    if (args.results/'config.json').exists() and not (args.results/'completed.json').exists():
        raise ValueError('Evaluation must finish before analysis')
    data=pd.read_csv(args.results/'episodes.csv')
    summary=pd.read_csv(args.results/'summary.csv')
    # Historical inputs are immutable; current presentations use active tasks only.
    data=data[data.scenario.isin(SCENARIOS)].copy()
    summary=summary[summary.scenario.isin(SCENARIOS)].copy()
    if data.empty or summary.empty or data.duplicated(['policy','scenario','seed']).any():
        raise ValueError('Analysis requires non-empty, unique episode evidence')
    counts=data.groupby(['policy','scenario']).size().rename('actual_n')
    reported=summary.set_index(['policy','scenario']).n
    if not reported.index.is_unique or not reported.sort_index().index.equals(counts.sort_index().index) or not np.array_equal(reported.sort_index(),counts.sort_index()):
        raise ValueError('Summary counts must match episode evidence')
    args.output.mkdir(parents=True,exist_ok=False)
    figures=args.output/'figures'; figures.mkdir()
    inputs={}
    def track(path):
        inputs[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (args.results/'episodes.csv',args.results/'summary.csv'):
        track(path)
    captions={}
    def save(fig,name,note=None):
        captions[name]=note
        finish(fig,name,note,output=figures)
    def count_note(frame):
        values=sorted(int(n) for n in frame.n.unique())
        return (f'每组 {values[0]} 个回合' if len(values)==1 else
                f'各组回合数不等（{min(values)}–{max(values)}）；逐组数量见输入汇总表')
    setup()
    names=[name for name in LABELS if name in set(summary.policy)]
    names+=sorted(set(summary.policy)-set(names))
    policy_label=lambda name: LABELS.get(name,name)
    scenarios=list(dict.fromkeys(summary.scenario))
    training=[name for name in names if (args.runs/name/'validation.csv').exists()]
    fig,ax=plt.subplots(figsize=(8.2,4.6))
    validation_counts=[]
    for name in training:
        path=args.runs/name/'validation.csv'; track(path)
        d=pd.read_csv(path)
        config_path=args.runs/name/'config.json'
        if config_path.exists():
            track(config_path)
            config=json.loads(config_path.read_text(encoding='utf-8'))
            if config.get('validation_seeds'):
                validation_counts.append(len(config['validation_seeds'])*len(config.get('validation_scenarios',['nominal'])))
        ax.plot(d.timesteps/1000,d.mean_return,label=policy_label(name),lw=1.5,
                linestyle='--' if 'noentropy' in name else '-')
    ax.axhline(200,color='black',linestyle=':',lw=.8)
    ax.set(title='验证集回报随训练步数的变化',xlabel='环境交互步数（千步）',ylabel='平均回报')
    if training:
        ax.legend(frameon=False,ncol=2,fontsize=9)
        n='/'.join(str(n) for n in sorted(set(validation_counts)))
        note=f'每点验证回合数为 {n}（来自运行配置）' if len(validation_counts)==len(training) else '各点回合数见原始验证记录'
        save(fig,'learning_curve.png',note+'；水平虚线为 200 分。')
    else:
        plt.close(fig)
    primary='nominal' if 'nominal' in scenarios else scenarios[0]
    d=summary[summary.scenario==primary].set_index('policy')
    plot_names=[name for name in names if name in d.index]
    d=d.loc[plot_names]
    fig,ax=plt.subplots(figsize=(8.2,4.5))
    ax.bar(range(len(d)),d.mean_return,color='#376a9c')
    ax.errorbar(range(len(d)),d.mean_return,yerr=1.96*d.std_return/np.sqrt(d.n),fmt='none',ecolor='black',capsize=4)
    ax.set_xticks(range(len(d)),[policy_label(x) for x in plot_names],fontsize=10)
    ax.set(title=f'独立测试集平均回报（{primary}）',ylabel='回报')
    ax.axhline(0,color='black',lw=.7)
    save(fig,'test_returns.png',count_note(d)+'；误差线为回合均值的近似 95% 置信区间。')
    fig,ax=plt.subplots(figsize=(8.2,4.5))
    x=np.arange(len(d)); w=.25
    for i,(key,label,color) in enumerate([('success_rate','稳定着陆','#376a9c'),('pad_success','目标区着陆','#6d8a6b'),('return_ge_200','回报达到 200','#b58b4f')]):
        ax.bar(x+(i-1)*w,100*d[key],width=w,label=label,color=color)
    ax.set_xticks(x,[policy_label(n) for n in plot_names],fontsize=10)
    ax.set(title='三种成功口径的区别',ylabel='比例（%）',ylim=(0,110)); ax.legend(frameon=False,ncol=3)
    save(fig,'success_metrics.png',count_note(d))
    fig,ax=plt.subplots(figsize=(8.2,4.5))
    for name in names:
        s=summary[summary.policy==name].set_index('scenario').reindex(scenarios)
        ax.plot(range(len(scenarios)),s.mean_return,'o-',label=policy_label(name))
    ax.set_xticks(range(len(scenarios)),scenarios)
    ax.set(title='各测试场景的策略表现',ylabel='平均回报'); ax.legend(frameon=False,ncol=2)
    save(fig,'robustness.png',count_note(summary))
    rng=np.random.default_rng(2026)
    pairs={}
    for scenario in scenarios:
        selected=data[(data.scenario==scenario)&data.policy.isin(['ppo_seed42','heuristic'])]
        g=selected.pivot(index='seed',columns='policy',values='total_return')
        if not {'ppo_seed42','heuristic'}.issubset(g.columns):
            continue
        paired=g[['ppo_seed42','heuristic']]
        if paired.isna().any().any():
            raise ValueError(f'Paired statistics require identical seeds: {scenario}')
        diff=(paired.ppo_seed42-paired.heuristic).to_numpy()
        samples=rng.choice(diff,size=(10000,len(diff)),replace=True).mean(axis=1)
        pairs[scenario]={'mean_difference':float(diff.mean()),'bootstrap_ci95':np.quantile(samples,[.025,.975]).tolist()}
    aggregates={}
    for scenario in scenarios:
        g=summary[(summary.scenario==scenario)&summary.policy.isin(['ppo_seed42','ppo_seed43','ppo_seed44'])]
        if g.empty:
            continue
        aggregates[scenario]={'training_runs':len(g),'mean_of_seed_means':float(g.mean_return.mean()),'sd_of_seed_means':float(g.mean_return.std(ddof=1)) if len(g)>1 else None,
            'mean_success_rate':float(g.success_rate.mean()),'mean_pad_success':float(g.pad_success.mean())}
    (args.output/'analysis.json').write_text(json.dumps({'paired_ppo42_minus_heuristic':pairs,'three_seed_aggregate':aggregates},indent=2),encoding='utf-8')
    for trace_file in sorted(args.demos.glob('*trace.csv')):
        if not trace_file.name.startswith('ppo_seed42_nominal_'): continue
        track(trace_file)
        trace=pd.read_csv(trace_file)
        fig,axes=plt.subplots(2,1,figsize=(8.2,5.8),sharex=True)
        t=trace.step/50
        for k,label in [('x','水平位置 x'),('vy','垂直速度 vy'),('angle','姿态角')]:
            axes[0].plot(t,trace[k],label=label,lw=1.3)
        axes[0].set(ylabel='环境状态值'); axes[0].legend(frameon=False,ncol=3)
        axes[1].step(t,trace.action,where='post',lw=.7,color='#376a9c')
        axes[1].set(yticks=[0,1,2,3],yticklabels=['关闭','左侧','主机','右侧'],xlabel='时间（秒）',ylabel='发动机动作')
        fig.suptitle('着陆过程中的状态与发动机动作',color='black',y=.99)
        save(fig,'decision_trace.png','位置和速度为环境缩放值，姿态角单位为弧度。')
        break
    record_provenance(args.output)
    (args.output/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf-8')
    (args.output/'captions.json').write_text(json.dumps(captions,indent=2,ensure_ascii=False),encoding='utf-8')
    (args.output/'completed.json').write_text(json.dumps(dict(figures=list(captions))),encoding='utf-8')

if __name__=='__main__': main()
