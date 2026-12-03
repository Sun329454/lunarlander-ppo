"""Paired, versioned reward experiment in contact-v1; no observation-noise tasks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .common import SCENARIOS, save_csv
from .paths import ROOT, RUNS_DIR
from .provenance import record_provenance
from .randomization import DR_CONFIG
from .rewards import GOAL_REWARD


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def repo_path(path):
    path=Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def make_protocol(output, smoke=False):
    seeds=[42] if smoke else [42,43,44]
    initialization={str(s):dict(path=repo_path(RUNS_DIR/f'ppo_seed{s}'/'final_model.zip'),
        sha256=sha(RUNS_DIR/f'ppo_seed{s}'/'final_model.zip')) for s in seeds}
    scenarios=['nominal','wind','wind_only_20'] if smoke else list(SCENARIOS)
    policies=[dict(name=f'{group}_seed{s}',group=group,training_seed=s,kind='ppo',
                   reward_version=reward,
                   model=repo_path(output/'runs'/f'{group}_seed{s}'/'best_model.zip'))
              for s in seeds for group,reward in [('original','original'),('goal','goal-v1')]]
    return dict(version='reward-v1', smoke=smoke, environment_version='contact-v1',
        design='paired continuation: same initial weights and optimizer, uniform wind, only terminal reward differs',
        train_seeds=seeds, initialization=initialization, additional_steps_per_run=16384 if smoke else 1048576,
        domain='randomized',randomization=DR_CONFIG,rewards={'original':'unchanged','goal-v1':GOAL_REWARD},
        primary='physical_pad_success in wind(15,1.5)',
        success_definition='natural stable termination, no body collision or out of bounds, center in pad, both actual ground contacts',
        validation=dict(seed_start=93000 if smoke else 13000,episodes=2 if smoke else 50,
            scenarios=['nominal','wind','wind_only_20'],every=65536,selection='physical-pad',
            rule='nominal>=0.90: (1,wind_mean,nominal,original_return); otherwise (0,nominal,wind_mean,original_return); first wins ties'),
        final_test=dict(seed_start=93100 if smoke else 70000,episodes_per_policy_scenario=2 if smoke else 100,
            scenarios={s:SCENARIOS[s] for s in scenarios},evaluation_reward='original, unshaped in contact-v1'),
        demo_seeds=list(range(80000,80020)),
        engineering_targets=dict(primary_improvement_pp=5,nominal_drop_limit_pp=3,positive_training_pairs_min=2),
        policies=policies+[dict(name='heuristic',group='heuristic',kind='heuristic',training_seed=None)])


def train(args):
    root=args.output.resolve()
    if root.exists():
        raise FileExistsError(root)
    protocol=make_protocol(root,args.smoke)
    root.mkdir(parents=True)
    write_json(root/'protocol.json',protocol)
    record_provenance(root)
    specs=[s for s in protocol['policies'] if s['kind']=='ppo']
    def one(spec):
        initial=protocol['initialization'][str(spec['training_seed'])]
        path=ROOT/initial['path']
        if sha(path)!=initial['sha256']:
            raise ValueError('Initialization changed')
        folder=root/'runs'/spec['name']; folder.mkdir(parents=True)
        validation=protocol['validation']
        command=[sys.executable,'-u','-m','lunarlander.train','--seed',str(spec['training_seed']),
            '--steps',str(protocol['additional_steps_per_run']),'--init-model',str(path),'--run-dir',str(folder),
            '--domain','randomized','--environment-version','contact-v1','--reward-version',spec['reward_version'],
            '--selection','physical-pad','--validation-scenarios',*validation['scenarios'],
            '--validation-episodes',str(validation['episodes']),'--validation-seed-start',str(validation['seed_start']),
            '--validation-every',str(validation['every'])]
        print(f'Starting {spec["name"]}',flush=True)
        with (folder/'stdout.log').open('w',encoding='utf-8') as out, (folder/'stderr.log').open('w',encoding='utf-8') as err:
            subprocess.run(command,cwd=ROOT,stdout=out,stderr=err,check=True)
        print(f'Completed {spec["name"]}',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one,specs))
    write_json(root/'training_completed.json',dict(runs=len(specs),steps=len(specs)*protocol['additional_steps_per_run']))
    write_json(root/'training_audit.json',audit_training(root))


def audit_training(root):
    protocol=read_json(root/'protocol.json')
    if not (root/'training_completed.json').exists():
        raise ValueError('All paired runs must complete before final evaluation')
    models={}
    for spec in protocol['policies']:
        if spec['kind']!='ppo': continue
        folder=root/'runs'/spec['name']
        config=read_json(folder/'config.json'); completed=read_json(folder/'completed.json')
        initial=protocol['initialization'][str(spec['training_seed'])]
        checks=[config['environment_version']=='contact-v1',config['reward_version']==spec['reward_version'],
            config['seed']==spec['training_seed'],config['domain']=='randomized',config['randomization']==DR_CONFIG,
            config['selection']=='physical-pad',config['initialization']['sha256']==initial['sha256'],
            sha(ROOT/initial['path'])==initial['sha256'],
            completed['actual_steps']==protocol['additional_steps_per_run'],
            config['validation_seeds']==list(range(protocol['validation']['seed_start'],protocol['validation']['seed_start']+protocol['validation']['episodes'])),
            config['validation_scenarios']==protocol['validation']['scenarios'],
            config['validation_every']==protocol['validation']['every'],
            sha(folder/'best_model.zip')==completed['best_sha256'],sha(folder/'final_model.zip')==completed['final_sha256']]
        history=pd.read_csv(folder/'validation.csv')
        keys=[tuple(json.loads(k)) for k in history.selection_key]
        best=read_json(folder/'best_checkpoint.json'); index=keys.index(max(keys))
        checks += [best['timesteps']==int(history.iloc[index].timesteps),
                   best['selection_key']==list(keys[index]),
                   int(history.iloc[-1].timesteps)==completed['actual_steps'],
                   int(history.iloc[-1].n_updates)==completed['n_updates']]
        if not all(checks):
            raise ValueError(f'Protocol/checkpoint mismatch: {spec["name"]}')
        models[spec['name']]=completed['best_sha256']
    for seed in protocol['train_seeds']:
        a=read_json(root/'runs'/f'original_seed{seed}'/'config.json')
        b=read_json(root/'runs'/f'goal_seed{seed}'/'config.json')
        for key in ('n_envs','n_steps','batch_size','n_epochs','gamma','gae_lambda','learning_rate','clip_range',
                    'ent_coef','vf_coef','max_grad_norm','net_arch','initialization','initial_model_timesteps'):
            if a[key]!=b[key]: raise ValueError(f'Unpaired training setting: {key}')
    return dict(passed=True,runs=len(models),protocol_sha256=sha(root/'protocol.json'),models=models)


def evaluate(args):
    root=args.study.resolve()
    if (root/'selection_lock.json').exists() or (root/'evaluation').exists():
        raise FileExistsError('Final test is already locked or started; use a new study')
    audit=audit_training(root)
    write_json(root/'selection_lock.json',{**audit,'selection_frozen_before_test':True})
    subprocess.run([sys.executable,'-u','-m','lunarlander.evaluate','--protocol',str(root/'protocol.json'),
                    '--output',str(root/'evaluation'),'--workers',str(args.workers)],cwd=ROOT,check=True)


def analyze(args):
    root=args.study.resolve(); output=args.output or root/'analysis'
    if output.exists(): raise FileExistsError(output)
    protocol=read_json(root/'protocol.json'); lock=read_json(root/'selection_lock.json')
    audit=audit_training(root)
    if audit['models']!=lock['models'] or audit['protocol_sha256']!=lock['protocol_sha256']:
        raise ValueError('Models or protocol changed after the final test lock')
    completed=read_json(root/'evaluation'/'completed.json')
    config=read_json(root/'evaluation'/'config.json')
    test=protocol['final_test']; data=pd.read_csv(root/'evaluation'/'episodes.csv')
    expected={(s['name'],scenario,seed) for s in protocol['policies'] for scenario in test['scenarios']
              for seed in range(test['seed_start'],test['seed_start']+test['episodes_per_policy_scenario'])}
    actual=set(data[['policy','scenario','seed']].itertuples(index=False,name=None))
    if actual!=expected or len(data)!=len(expected) or completed['episodes']!=len(expected):
        raise ValueError('Incomplete or duplicated evaluation matrix')
    if set(data.environment_version)!= {'contact-v1'} or config['protocol_sha256']!=lock['protocol_sha256']:
        raise ValueError('Evaluation provenance mismatch')
    if {s['name']:s['model_sha256'] for s in config['policies'] if s['kind']=='ppo'}!=lock['models']:
        raise ValueError('Evaluation models differ from pre-test lock')
    ppo=data[data.group.isin(['original','goal'])]
    metrics=['physical_pad_success','crashed','out_of_bounds','timeout','stable_center_outside',
             'total_return','fuel_penalty','length']
    per_seed=ppo.groupby(['group','training_seed','scenario'])[metrics].mean().reset_index()
    aggregate=per_seed.groupby(['group','scenario'])[metrics].mean().reset_index()
    paired=per_seed.pivot(index=['training_seed','scenario'],columns='group',values='physical_pad_success')
    paired['difference_pp']=100*(paired.goal-paired.original)
    deltas=paired.xs('wind',level='scenario').difference_pp
    nominal_delta=float(paired.xs('nominal',level='scenario').difference_pp.mean())
    targets=protocol['engineering_targets']
    passed=bool(not protocol['smoke'] and deltas.mean()>=targets['primary_improvement_pp'] and
                nominal_delta>=-targets['nominal_drop_limit_pp'] and (deltas>0).sum()>=targets['positive_training_pairs_min'])
    # Paired two-way bootstrap: resample training runs AND shared episode seeds.
    primary=ppo[ppo.scenario=='wind'].pivot(index=['training_seed','seed'],columns='group',values='physical_pad_success')
    diff=(primary.goal-primary.original).unstack('seed').to_numpy()
    rng=np.random.default_rng(20261203); samples=[]
    for _ in range(10000):
        sampled=diff[rng.integers(diff.shape[0],size=diff.shape[0])][:,rng.integers(diff.shape[1],size=diff.shape[1])]
        samples.append(float(sampled.mean()*100))
    ci=np.quantile(samples,[.025,.975]).tolist()
    output.mkdir()
    save_csv(output/'per_seed.csv',per_seed.to_dict('records'))
    save_csv(output/'aggregate.csv',aggregate.to_dict('records'))
    save_csv(output/'paired.csv',paired.reset_index().to_dict('records'))
    result=dict(primary_difference_pp=float(deltas.mean()),paired_bootstrap_ci95_pp=ci,
        nominal_difference_pp=nominal_delta,positive_training_pairs=int((deltas>0).sum()),
        performance_target_met=passed,baseline_reward='goal-v1',historical_control_reward='original',
        smoke=protocol['smoke'],episodes=len(data),training_audit=audit,
        episode_sha256=sha(root/'evaluation'/'episodes.csv'))
    write_json(output/'analysis.json',result)
    lines=['# 目标对齐奖励对照：reward-v1','',
        '本轮只改变终止奖励；两组均在 contact-v1 中使用相同随机风分布继续训练。',
        '所有回报均为同一修复环境的原始回报，不能与旧环境历史成功率直接相减。','',
        ('结果达到预设性能改善标准。' if passed else '本轮未达到预设性能改善标准，不能据此宣称稳定提升。') if not protocol['smoke'] else '仅流程检查，不能用于判断奖励效果。',
        '当前使用 goal-v1 作为后续奖励改进的基线，依据是其终止成功奖励与任务判据一致；原奖励作为历史对照。',
        '这不等于证明整个累计奖励与最大化成功率严格等价，密集奖励和控制成本的权重仍需后续验证。','',
        '| 场景 | 原奖励目标区率 | 新奖励目标区率 | 原奖励碰撞率 | 新奖励碰撞率 |',
        '|---|---:|---:|---:|---:|']
    for scenario in ('nominal','wind','wind_only_20','combined_20_2'):
        rows=aggregate[aggregate.scenario==scenario].set_index('group')
        if rows.empty: continue
        a,b=rows.loc['original'],rows.loc['goal']
        lines.append(f'| {scenario} | {a.physical_pad_success:.1%} | {b.physical_pad_success:.1%} | {a.crashed:.1%} | {b.crashed:.1%} |')
    lines += ['',f'主场景差值：{deltas.mean():+.1f} 个百分点；配对 bootstrap 95% 区间 [{ci[0]:+.1f}, {ci[1]:+.1f}]。',
        f'各训练种子的主场景差值（百分点）：{ {int(k):round(v,1) for k,v in deltas.items()} }。',
        f'独立测试共 {len(data):,} 回合；训练种子数为 {len(protocol["train_seeds"])}。',
        '预设性能改善标准：主场景至少 +5 个百分点，标准场景下降不超过 3 个百分点，至少 2/3 训练种子改善。此标准不判断任务定义是否正确。',
        '中心位于平台内且双腿接触地面，不保证两只脚均在平台边界内，也不保证首次触地平稳。',
        '首次触地状态、超时、平台外停稳、发动机成本和回合长度见 evaluation/summary.csv；不同奖励的训练回报不作直接比较。',
        '验证种子与最终测试种子分离，最终测试前锁定模型；未用最终测试重新选模型或调整奖励。']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    from .analyze import setup,finish
    import matplotlib.pyplot as plt
    setup(); fig,ax=plt.subplots(figsize=(8.2,4.6))
    scenarios=[s for s in ('nominal','wind','wind_only_20','combined_20_2') if s in test['scenarios']]
    labels={'nominal':'标准环境','wind':'组合风 15/1.5','wind_only_20':'纯风 20','combined_20_2':'组合风 20/2'}
    x=np.arange(len(scenarios))
    for offset,group,label,color in [(-.18,'original','原奖励','#376a9c'),(.18,'goal','目标对齐奖励','#8aa6bf')]:
        rows=aggregate[aggregate.group==group].set_index('scenario').loc[scenarios]
        ax.bar(x+offset,rows.physical_pad_success*100,.36,label=label,color=color)
        for i,scenario in enumerate(scenarios):
            values=per_seed[(per_seed.group==group)&(per_seed.scenario==scenario)].physical_pad_success.to_numpy()*100
            ax.scatter(np.full(len(values),x[i]+offset),values,color='black',s=15,zorder=3)
    ax.set_xticks(x,[labels[s] for s in scenarios]); ax.set(ylabel='目标区着陆率（%）',ylim=(0,105),title='目标对齐奖励的着陆表现')
    ax.legend(frameon=False)
    finish(fig,'reward_comparison.png','黑点为各训练种子的成功率；柱高为训练种子均值。',output=output)
    record_provenance(output)
    write_json(output/'completed.json',dict(passed=True,episodes=len(data),performance_target_met=passed,baseline_reward='goal-v1'))
    print(json.dumps(result,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    training=sub.add_parser('train'); training.add_argument('--output',type=Path,required=True)
    training.add_argument('--smoke',action='store_true'); training.add_argument('--workers',type=int,default=3)
    evaluation=sub.add_parser('evaluate'); evaluation.add_argument('--study',type=Path,required=True)
    evaluation.add_argument('--workers',type=int,default=6)
    analysis=sub.add_parser('analyze'); analysis.add_argument('--study',type=Path,required=True)
    analysis.add_argument('--output',type=Path,help='New analysis directory; preserve historical conclusions and data')
    args=parser.parse_args()
    if getattr(args,'workers',1)<1: parser.error('workers must be positive')
    {'train':train,'evaluate':evaluate,'analyze':analyze}[args.command](args)


if __name__=='__main__':
    main()
