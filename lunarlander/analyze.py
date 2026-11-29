"""Regenerate figures and paired statistics from the saved episode-level evidence."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from .paths import RUNS_DIR, RESULTS_DIR, FIGURES_DIR, DEMOS_DIR

LABELS={'random':'随机策略','heuristic':'规则策略','ppo_seed42':'PPO 42','ppo_seed43':'PPO 43',
        'ppo_seed44':'PPO 44','ppo_noentropy_seed42':'PPO 无熵奖励'}

def setup():
    for p in ['C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/simhei.ttf']:
        from pathlib import Path
        if Path(p).exists(): font_manager.fontManager.addfont(p)
    plt.rcParams.update({'font.family':['Arial','SimHei'],'font.size':11,'axes.unicode_minus':False,
        'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black','xtick.color':'black',
        'ytick.color':'black','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})

def finish(fig,name,note=None):
    fig.text(.1,.025,'资料来源：Gymnasium',ha='left',color='black',fontsize=10)
    if note: fig.text(.1,.065,'注：'+note,ha='left',color='black',fontsize=9)
    fig.tight_layout(rect=(0,.1 if note else .07,1,.96))
    fig.savefig(FIGURES_DIR/name,dpi=180)
    plt.close(fig)

def main():
    setup(); FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data=pd.read_csv(RESULTS_DIR/'episodes.csv')
    summary=pd.read_csv(RESULTS_DIR/'summary.csv')
    fig,ax=plt.subplots(figsize=(8.2,4.6))
    for name in ['ppo_seed42','ppo_seed43','ppo_seed44','ppo_noentropy_seed42']:
        d=pd.read_csv(RUNS_DIR/name/'validation.csv')
        ax.plot(d.timesteps/1000,d.mean_return,label=LABELS[name],lw=1.5,
                linestyle='--' if 'noentropy' in name else '-')
    ax.axhline(200,color='black',linestyle=':',lw=.8)
    ax.set(title='验证集回报随训练步数的变化',xlabel='环境交互步数（千步）',ylabel='平均回报')
    ax.legend(frameon=False,ncol=2,fontsize=9)
    finish(fig,'learning_curve.png','每个点为固定 10 个验证回合的均值；虚线水平线为 200 分。')
    names=list(LABELS)
    d=summary[summary.scenario=='nominal'].set_index('policy').loc[names]
    fig,ax=plt.subplots(figsize=(8.2,4.5))
    ax.bar(range(len(d)),d.mean_return,color=['#aaaaaa','#777777','#376a9c','#376a9c','#376a9c','#b58b4f'])
    ax.errorbar(range(len(d)),d.mean_return,yerr=1.96*d.std_return/np.sqrt(d.n),fmt='none',ecolor='black',capsize=4)
    ax.set_xticks(range(len(d)),[LABELS[x] for x in names],fontsize=10)
    ax.set(title='独立测试集平均回报',ylabel='回报')
    ax.axhline(0,color='black',lw=.7)
    counts='/'.join(str(int(n)) for n in sorted(d.n.unique()))
    finish(fig,'test_returns.png',f'每种策略 {counts} 个回合；误差线为回合均值的近似 95% 置信区间。')
    fig,ax=plt.subplots(figsize=(8.2,4.5))
    x=np.arange(len(d)); w=.25
    for i,(key,label,color) in enumerate([('success_rate','稳定着陆','#376a9c'),('pad_success','目标区着陆','#6d8a6b'),('return_ge_200','回报达到 200','#b58b4f')]):
        ax.bar(x+(i-1)*w,100*d[key],width=w,label=label,color=color)
    ax.set_xticks(x,[LABELS[n] for n in names],fontsize=10)
    ax.set(title='三种成功口径的区别',ylabel='比例（%）',ylim=(0,110)); ax.legend(frameon=False,ncol=3)
    finish(fig,'success_metrics.png')
    fig,ax=plt.subplots(figsize=(8.2,4.5))
    for name in ['heuristic','ppo_seed42','ppo_seed43','ppo_seed44']:
        s=summary[summary.policy==name].set_index('scenario').loc[['nominal','wind','noise']]
        ax.plot([0,1,2],s.mean_return,'o-',label=LABELS[name])
    ax.set_xticks([0,1,2],['标准环境','风与湍流','观测噪声'])
    ax.set(title='未经扰动训练的策略表现',ylabel='平均回报'); ax.legend(frameon=False,ncol=2)
    counts='/'.join(str(int(n)) for n in sorted(summary.n.unique()))
    finish(fig,'robustness.png',f'每种策略、每个场景各 {counts} 回合；不在扰动测试集调参。')
    rng=np.random.default_rng(2026)
    pairs={}
    for scenario in ['nominal','wind','noise']:
        g=data[data.scenario==scenario].pivot(index='seed',columns='policy',values='total_return')
        diff=(g.ppo_seed42-g.heuristic).to_numpy()
        samples=rng.choice(diff,size=(10000,len(diff)),replace=True).mean(axis=1)
        pairs[scenario]={'mean_difference':float(diff.mean()),'bootstrap_ci95':np.quantile(samples,[.025,.975]).tolist()}
    aggregates={}
    for scenario in ['nominal','wind','noise']:
        g=summary[(summary.scenario==scenario)&summary.policy.isin(['ppo_seed42','ppo_seed43','ppo_seed44'])]
        aggregates[scenario]={'mean_of_seed_means':float(g.mean_return.mean()),'sd_of_seed_means':float(g.mean_return.std(ddof=1)),
            'mean_success_rate':float(g.success_rate.mean()),'mean_pad_success':float(g.pad_success.mean())}
    (RESULTS_DIR/'analysis.json').write_text(json.dumps({'paired_ppo42_minus_heuristic':pairs,'three_seed_aggregate':aggregates},indent=2),encoding='utf-8')
    for trace_file in sorted((DEMOS_DIR).glob('*trace.csv')):
        if not trace_file.name.startswith('ppo_seed42_nominal_'): continue
        trace=pd.read_csv(trace_file)
        fig,axes=plt.subplots(2,1,figsize=(8.2,5.8),sharex=True)
        t=trace.step/50
        for k,label in [('x','水平位置 x'),('vy','垂直速度 vy'),('angle','姿态角')]:
            axes[0].plot(t,trace[k],label=label,lw=1.3)
        axes[0].set(ylabel='环境状态值'); axes[0].legend(frameon=False,ncol=3)
        axes[1].step(t,trace.action,where='post',lw=.7,color='#376a9c')
        axes[1].set(yticks=[0,1,2,3],yticklabels=['关闭','左侧','主机','右侧'],xlabel='时间（秒）',ylabel='发动机动作')
        fig.suptitle('着陆过程中的状态与发动机动作',color='black',y=.99)
        finish(fig,'decision_trace.png','位置和速度为环境缩放值，姿态角单位为弧度。')
        break

if __name__=='__main__': main()
