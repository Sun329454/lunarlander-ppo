"""Paired continuation experiment: only the wind sampling distribution changes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .common import SCENARIOS, save_csv
from .paths import ROOT
from .provenance import record_provenance
from .study_reward import sha, read_json, write_json, repo_path
from .stratified import selection_key
from .wind_focus import distribution_config

GROUPS = {'uniform':'uniform', 'focused':'focused-v1'}
PARENT = ROOT/'artifacts'/'reward_study_v1'


def make_protocol(output, smoke=False):
    seeds = [42] if smoke else [42,43,44]
    parent_lock = read_json(PARENT/'selection_lock.json')
    initialization = {}
    for seed in seeds:
        folder = PARENT/'runs'/f'goal_seed{seed}'
        path = folder/'best_model.zip'
        config = read_json(folder/'config.json')
        best = read_json(folder/'best_checkpoint.json')
        digest = sha(path)
        if digest != parent_lock['models'][f'goal_seed{seed}'] or config['reward_version'] != 'goal-v1':
            raise ValueError('Parent checkpoint differs from frozen goal-v1 baseline')
        initialization[str(seed)] = dict(path=repo_path(path),sha256=digest,
            parent_study='reward_study_v1',parent_selected_additional_steps=best['timesteps'],
            lineage_steps=config['initial_model_timesteps']+best['timesteps'])
    scenarios = ['nominal','wind','wind_only_20'] if smoke else list(SCENARIOS)
    policies = [dict(name=f'{group}_seed{s}',group=group,training_seed=s,kind='ppo',
                     reward_version='goal-v1',wind_distribution=distribution,
                     model=repo_path(output/'runs'/f'{group}_seed{s}'/'best_model.zip'))
                for s in seeds for group,distribution in GROUPS.items()]
    return dict(version='wind-focus-v1',smoke=smoke,environment_version='contact-v1',reward_version='goal-v1',
        design='paired continuation from frozen goal-v1 checkpoints; same optimizer and budget; only wind sampling differs',
        train_seeds=seeds,initialization=initialization,additional_steps_per_run=16384 if smoke else 1048576,
        domain='randomized',distributions={g:distribution_config(d) for g,d in GROUPS.items()},
        fixed_learning_rate=.0003,primary='physical_pad_success in wind(15,1.5)',
        success_definition='natural stable termination, no collision/out of bounds, center in physical pad, both actual ground contacts',
        validation=dict(seed_start=95000 if smoke else 14000,episodes=2 if smoke else 50,
            scenarios=['nominal','wind','wind_only_20'],every=65536,selection='physical-pad',
            rule='nominal>=0.90: (1,wind_mean,nominal,original_return); otherwise (0,nominal,wind_mean,original_return); first wins ties'),
        final_test=dict(seed_start=95100 if smoke else 75000,episodes_per_policy_scenario=2 if smoke else 100,
            scenarios={s:SCENARIOS[s] for s in scenarios},evaluation_reward='original, unshaped in contact-v1'),
        demos=dict(training_seed=42,episode_seed=81000,scenarios=['nominal','wind','combined_20_2'],selection='fixed before test; no success filtering'),
        engineering_targets=dict(primary_improvement_pp=5,nominal_drop_limit_pp=3,positive_training_pairs_min=2),
        policies=policies+[dict(name='heuristic',group='heuristic',kind='heuristic',training_seed=None)])


def train(args):
    root = args.output.resolve()
    if root.exists(): raise FileExistsError(root)
    protocol = make_protocol(root,args.smoke)
    root.mkdir(parents=True)
    write_json(root/'protocol.json',protocol)
    record_provenance(root)
    specs = [s for s in protocol['policies'] if s['kind']=='ppo']
    def one(spec):
        initial = protocol['initialization'][str(spec['training_seed'])]
        path = ROOT/initial['path']
        if sha(path)!=initial['sha256']: raise ValueError('Initialization changed')
        folder = root/'runs'/spec['name']; folder.mkdir(parents=True)
        v = protocol['validation']
        command = [sys.executable,'-u','-m','lunarlander.train','--seed',str(spec['training_seed']),
            '--steps',str(protocol['additional_steps_per_run']),'--init-model',str(path),'--run-dir',str(folder),
            '--domain','randomized','--wind-distribution',spec['wind_distribution'],
            '--environment-version','contact-v1','--reward-version','goal-v1','--selection','physical-pad',
            '--validation-scenarios',*v['scenarios'],'--validation-episodes',str(v['episodes']),
            '--validation-seed-start',str(v['seed_start']),'--validation-every',str(v['every'])]
        print(f'Starting {spec["name"]}',flush=True)
        with (folder/'stdout.log').open('w',encoding='utf-8') as out,(folder/'stderr.log').open('w',encoding='utf-8') as err:
            subprocess.run(command,cwd=ROOT,stdout=out,stderr=err,check=True)
        print(f'Completed {spec["name"]}',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool: list(pool.map(one,specs))
    write_json(root/'training_completed.json',dict(runs=len(specs),steps=len(specs)*protocol['additional_steps_per_run']))
    write_json(root/'training_audit.json',audit_training(root))


def audit_training(root):
    p = read_json(root/'protocol.json'); v = p['validation']
    if not (root/'training_completed.json').exists(): raise ValueError('Training not complete')
    models,exposures = {},[]
    paired_keys = ('n_envs','n_steps','batch_size','n_epochs','gamma','gae_lambda','learning_rate','clip_range',
                   'ent_coef','vf_coef','max_grad_norm','net_arch','initialization','initial_model_timesteps',
                   'environment_version','reward_version','terminal_reward','normalize_rewards','normalize_observations')
    for spec in p['policies']:
        if spec['kind']!='ppo': continue
        folder = root/'runs'/spec['name']; c = read_json(folder/'config.json'); done = read_json(folder/'completed.json')
        initial = p['initialization'][str(spec['training_seed'])]
        history = pd.read_csv(folder/'validation.csv')
        keys = []
        for row in history.itertuples():
            records = pd.read_csv(folder/f'validation_{row.timesteps}_post_update.csv')
            expected = {(s,seed) for s in v['scenarios'] for seed in range(v['seed_start'],v['seed_start']+v['episodes'])}
            if set(records[['scenario','seed']].itertuples(index=False,name=None))!=expected or len(records)!=len(expected):
                raise ValueError('Incomplete validation matrix')
            key = selection_key(records.loc[records.scenario=='nominal','physical_pad_success'].mean(),
                records.loc[records.scenario!='nominal','physical_pad_success'].mean(),records.total_return.mean())
            if not np.allclose(key,read_json_value(row.selection_key),rtol=0,atol=1e-10):
                raise ValueError('Validation score differs from episode records')
            keys.append(tuple(read_json_value(row.selection_key)))
        best = read_json(folder/'best_checkpoint.json'); winner = keys.index(max(keys))
        checks = [c['environment_version']=='contact-v1',c['reward_version']=='goal-v1',
            c['seed']==spec['training_seed'],c['domain']=='randomized',c['wind_distribution']==spec['wind_distribution'],
            c['randomization']==p['distributions'][spec['group']],c['selection']=='physical-pad',
            c['learning_rate']==p['fixed_learning_rate'],c['initialization']['retains_optimizer'],
            c['initialization']['sha256']==initial['sha256'],sha(ROOT/initial['path'])==initial['sha256'],
            done['actual_steps']==p['additional_steps_per_run'],c['requested_steps']==p['additional_steps_per_run'],
            c['validation_seeds']==list(range(v['seed_start'],v['seed_start']+v['episodes'])),
            c['validation_scenarios']==v['scenarios'],c['validation_every']==v['every'],
            best['timesteps']==int(history.iloc[winner].timesteps),best['selection_key']==list(keys[winner]),
            int(history.iloc[-1].timesteps)==done['actual_steps'],int(history.iloc[-1].n_updates)==done['n_updates'],
            sha(folder/'best_model.zip')==done['best_sha256'],sha(folder/'final_model.zip')==done['final_sha256']]
        exposure = read_json(folder/'wind_exposure.json')
        categories = {b:{k:sum(e['categories'][b][k] for e in exposure) for k in ('episodes_started','steps')}
                      for b in ('nominal','full_range','medium_strong')}
        total_steps = sum(x['steps'] for x in categories.values())
        total_episodes = sum(x['episodes_started'] for x in categories.values())
        hard = {k:sum(e['hard_corner'][k] for e in exposure) for k in ('episodes_started','steps')}
        checks += [len(exposure)==c['n_envs'],total_steps==done['actual_steps']]
        monitor = pd.concat([pd.read_csv(f,skiprows=1) for f in (folder/'monitor').glob('*.monitor.csv')],ignore_index=True)
        checks += [set(monitor.reward_version)=={'goal-v1'},monitor.wind_power.between(0,20).all(),
            monitor.turbulence_power.between(0,2).all(),len(monitor)+c['n_envs']==total_episodes,
            (monitor.hard_corner==((monitor.wind_power>=15)&(monitor.turbulence_power>=1.5)).astype(int)).all()]
        focused = monitor[monitor.wind_band=='medium_strong']; nominal = monitor[monitor.wind_band=='nominal']
        checks += [focused.wind_power.between(10,20).all(),focused.turbulence_power.between(1,2).all(),
            (nominal.wind_power==0).all(),(nominal.turbulence_power==0).all()]
        if spec['group']=='uniform': checks += [categories['medium_strong']['episodes_started']==0]
        if not all(checks): raise ValueError(f'Protocol/checkpoint/exposure mismatch: {spec["name"]}')
        models[spec['name']] = done['best_sha256']
        for band,counts in {**categories,'hard_corner':hard}.items():
            exposures.append(dict(policy=spec['name'],group=spec['group'],training_seed=spec['training_seed'],band=band,
                **counts,episode_fraction=counts['episodes_started']/total_episodes,step_fraction=counts['steps']/total_steps))
    for seed in p['train_seeds']:
        a = read_json(root/'runs'/f'uniform_seed{seed}'/'config.json')
        b = read_json(root/'runs'/f'focused_seed{seed}'/'config.json')
        for key in paired_keys:
            if a[key]!=b[key]: raise ValueError(f'Unpaired setting: {key}')
    return dict(passed=True,runs=len(models),protocol_sha256=sha(root/'protocol.json'),models=models,exposure=exposures)


def read_json_value(value):
    import json
    return json.loads(value)


def engineering_target_met(protocol, primary_count_delta, nominal_count_delta, episodes_per_group, positive_pairs):
    """Compare integer success counts so exactly +5 pp cannot round below +5."""
    targets = protocol['engineering_targets']
    return bool(not protocol['smoke'] and
        primary_count_delta*100 >= targets['primary_improvement_pp']*episodes_per_group and
        nominal_count_delta*100 >= -targets['nominal_drop_limit_pp']*episodes_per_group and
        positive_pairs >= targets['positive_training_pairs_min'])


def evaluate(args):
    root = args.study.resolve()
    if (root/'selection_lock.json').exists() or (root/'evaluation').exists():
        raise FileExistsError('Final test is already locked or started')
    audit = audit_training(root)
    write_json(root/'selection_lock.json',{**audit,'selection_frozen_before_test':True})
    subprocess.run([sys.executable,'-u','-m','lunarlander.evaluate','--protocol',str(root/'protocol.json'),
        '--output',str(root/'evaluation'),'--workers',str(args.workers)],cwd=ROOT,check=True)


def analyze(args):
    root = args.study.resolve(); output = args.output or root/'analysis'
    if output.exists(): raise FileExistsError(output)
    p = read_json(root/'protocol.json'); lock = read_json(root/'selection_lock.json'); audit = audit_training(root)
    config = read_json(root/'evaluation'/'config.json'); done = read_json(root/'evaluation'/'completed.json')
    data = pd.read_csv(root/'evaluation'/'episodes.csv'); test = p['final_test']
    expected = {(s['name'],scene,seed) for s in p['policies'] for scene in test['scenarios']
                for seed in range(test['seed_start'],test['seed_start']+test['episodes_per_policy_scenario'])}
    if set(data[['policy','scenario','seed']].itertuples(index=False,name=None))!=expected or len(data)!=len(expected) or done['episodes']!=len(expected):
        raise ValueError('Incomplete or duplicated final test matrix')
    if (audit['models']!=lock['models'] or audit['protocol_sha256']!=lock['protocol_sha256'] or
        config['protocol_sha256']!=lock['protocol_sha256'] or set(data.environment_version)!={'contact-v1'} or
        {s['name']:s['model_sha256'] for s in config['policies'] if s['kind']=='ppo'}!=lock['models']):
        raise ValueError('Final test provenance mismatch')
    ppo = data[data.group.isin(GROUPS)].copy()
    for column in ('first_contact_vx','first_contact_vy','first_contact_angle'):
        ppo['abs_'+column] = ppo[column].abs()
    metrics = ['physical_pad_success','crashed','out_of_bounds','timeout','stable_center_outside','total_return','fuel_penalty','length',
               'first_contact_vx','first_contact_vy','first_contact_angle',
               'abs_first_contact_vx','abs_first_contact_vy','abs_first_contact_angle']
    per_seed = ppo.groupby(['group','training_seed','scenario'])[metrics].mean().reset_index()
    aggregate = per_seed.groupby(['group','scenario'])[metrics].mean().reset_index()
    paired = per_seed.pivot(index=['training_seed','scenario'],columns='group',values='physical_pad_success')
    paired['difference_pp'] = 100*(paired.focused-paired.uniform)
    deltas = paired.xs('wind',level='scenario').difference_pp
    counts = ppo.groupby(['scenario','group']).physical_pad_success.sum().unstack('group')
    primary_count_delta = int(counts.loc['wind','focused']-counts.loc['wind','uniform'])
    nominal_count_delta = int(counts.loc['nominal','focused']-counts.loc['nominal','uniform'])
    episodes_per_group = len(p['train_seeds'])*test['episodes_per_policy_scenario']
    primary_delta = primary_count_delta*100/episodes_per_group
    nominal_delta = nominal_count_delta*100/episodes_per_group
    passed = engineering_target_met(p,primary_count_delta,nominal_count_delta,episodes_per_group,int((deltas>0).sum()))
    primary = ppo[ppo.scenario=='wind'].pivot(index=['training_seed','seed'],columns='group',values='physical_pad_success')
    diff = (primary.focused-primary.uniform).unstack('seed').to_numpy(); rng = np.random.default_rng(20261203)
    samples = [float(diff[rng.integers(diff.shape[0],size=diff.shape[0])][:,rng.integers(diff.shape[1],size=diff.shape[1])].mean()*100)
               for _ in range(10000)]
    ci = np.quantile(samples,[.025,.975]).tolist()
    result = dict(primary_difference_pp=primary_delta,paired_bootstrap_ci95_pp=ci,nominal_difference_pp=nominal_delta,
        positive_training_pairs=int((deltas>0).sum()),performance_target_met=passed,
        recommended_distribution='focused-v1' if passed else 'uniform',baseline_reward='goal-v1',
        smoke=p['smoke'],episodes=len(data),episode_sha256=sha(root/'evaluation'/'episodes.csv'))
    output.mkdir()
    for name,frame in [('per_seed',per_seed),('aggregate',aggregate),('paired',paired.reset_index())]:
        save_csv(output/f'{name}.csv',frame.to_dict('records'))
    save_csv(output/'wind_exposure.csv',audit['exposure']); write_json(output/'analysis.json',result)
    lines = ['# 风场采样优化：wind-focus-v1','',
        '两组从 reward-v1 的同一组 goal-v1 最佳检查点继续训练，保留优化器；每个训练种子内初始状态严格配对。',
        '固定 contact-v1、goal-v1、PPO 参数和 3e-4 学习率，每次新增 1,048,576 步；只改变风场采样。' if not p['smoke'] else '仅短程流程检查，不作性能结论。',
        '对照：25% 无风 + 75% 全范围随机风。候选：25% 无风 + 50% 全范围 + 25% 中强联合风。',
        '全范围 W∈[0,20]、T∈[0,2]；中强范围 W∈[10,20]、T∈[1,2]，区间内独立均匀采样。',
        '每回合重采样一次；沿用环境中的随时间变化风力和湍流公式，任一腿触地后仍停止施加风力。未降低最终测试难度。','',
        '| 场景 | 均匀随机风目标区率 | 中强风加权目标区率 | 均匀碰撞率 | 加权碰撞率 |','|---|---:|---:|---:|---:|']
    for scenario in ('nominal','wind','wind_only_20','combined_20_2'):
        rows = aggregate[aggregate.scenario==scenario].set_index('group')
        if rows.empty: continue
        a,b = rows.loc['uniform'],rows.loc['focused']
        lines.append(f'| {scenario} | {a.physical_pad_success:.1%} | {b.physical_pad_success:.1%} | {a.crashed:.1%} | {b.crashed:.1%} |')
    lines += ['',f'主指标差值 {primary_delta:+.1f} 个百分点，配对双向 bootstrap 95% 区间 [{ci[0]:+.1f}, {ci[1]:+.1f}]。',
        f'训练种子差值（百分点）：{ {int(k):round(v,1) for k,v in deltas.items()} }。',
        'bootstrap 同时对训练种子和两组共用的测试种子重采样；仅 3 个训练种子，区间精度有限。',
        ('达到预设工程改善标准，推荐采用 focused-v1。' if passed else '未达到预设工程改善标准，保留 uniform 作为风训练默认方案；候选代码和全部结果留存。') if not p['smoke'] else '本结果不能用于选择训练分布。',
        '工程标准：主场景至少 +5 个百分点，标准场景下降不超过 3 个百分点，至少 2/3 训练种子改善；此标准与奖励定义是否正确无关。','',
        '强风角落定义 W≥15 且 T≥1.5，理论回合概率由 4.6875% 提高到 9.375%；实际回合与训练步暴露比例见 wind_exposure.csv。',
        '暴露统计包含末尾未完成回合的训练步，回合数为已启动数；刚自动重置但尚未执行动作的回合计入启动数。',
        f'最终测试 {len(data):,} 回合，验证与最终测试种子分离，先锁定模型再测试，未用测试重新选点或调参。',
        '主结论比较本轮相同步数的两组；不把本轮与旧实验 57% 的差值归因于采样策略。',
        '原始环境回报只用于同口径辅助分析；平台外停稳、超时、控制成本、回合长度、首次触地状态见 aggregate.csv 和 evaluation/summary.csv。',
        '首次触地速度/角度均值仅覆盖发生触地的回合，使用环境归一化坐标，并非物理单位；同时提供绝对值均值，避免正负抵消，但不作平稳着陆证明。',
        '成功要求自然停稳、无碰撞/越界、中心在平台内且双腿实际接触地面；不保证两脚均在平台边界内或首次触地平缓。',
        '演示固定训练种子 42、种子 81000 的标准/主风/最强组合风，不按成败筛选，视频不能代替整体测试。']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    from .analyze import setup,finish
    import matplotlib.pyplot as plt
    setup(); fig,ax = plt.subplots(figsize=(8.2,4.6))
    scenes = [s for s in ('nominal','wind','wind_only_20','combined_20_2') if s in test['scenarios']]
    labels = {'nominal':'标准环境','wind':'组合风 15/1.5','wind_only_20':'纯风 20','combined_20_2':'组合风 20/2'}
    x = np.arange(len(scenes))
    for offset,group,label,color in [(-.18,'uniform','均匀随机风','#376a9c'),(.18,'focused','中强风加权','#8aa6bf')]:
        rows = aggregate[aggregate.group==group].set_index('scenario').loc[scenes]
        ax.bar(x+offset,rows.physical_pad_success*100,.36,label=label,color=color)
        for i,scene in enumerate(scenes):
            values = per_seed[(per_seed.group==group)&(per_seed.scenario==scene)].physical_pad_success.to_numpy()*100
            ax.scatter(np.full(len(values),x[i]+offset),values,color='black',s=15,zorder=3)
    ax.set_xticks(x,[labels[s] for s in scenes]); ax.set(ylabel='目标区着陆率（%）',ylim=(0,105),title='增加中强风训练比例后的着陆表现')
    ax.legend(frameon=False); finish(fig,'wind_comparison.png','黑点为各训练种子的成功率；柱高为训练种子均值。',output=output)
    record_provenance(output); write_json(output/'completed.json',dict(passed=True,**result))
    print(result,flush=True)


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest='command',required=True)
    training = sub.add_parser('train'); training.add_argument('--output',type=Path,required=True)
    training.add_argument('--smoke',action='store_true'); training.add_argument('--workers',type=int,default=3)
    evaluation = sub.add_parser('evaluate'); evaluation.add_argument('--study',type=Path,required=True)
    evaluation.add_argument('--workers',type=int,default=6)
    analysis = sub.add_parser('analyze'); analysis.add_argument('--study',type=Path,required=True); analysis.add_argument('--output',type=Path)
    args = parser.parse_args()
    if getattr(args,'workers',1)<1: parser.error('workers must be positive')
    {'train':train,'evaluate':evaluate,'analyze':analyze}[args.command](args)


if __name__=='__main__': main()
