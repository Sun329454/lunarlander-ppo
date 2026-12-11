"""Audit the locked axis experiment and report matched outcomes and failure strata."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from lunarlander.study_axis_adaptive import verify
from lunarlander.study_probe import sha
from scripts.report_adaptive import paired


def audit(out):
    protocol = verify(out)
    lock = json.loads((out/'selected.json').read_text())
    if sha(out/'protocol.json') != lock['protocol_sha'] or sha(out/'validation.csv') != lock['validation_sha']:
        raise ValueError('Changed locked selection inputs')
    datasets = {}
    for name, split, seeds, arms in (
        ('validation.csv','validation',protocol['historical_seeds'],[s['name'] for s in protocol['candidates']]),
        ('episodes.csv','historical_test',protocol['historical_seeds'],['reference','candidate']),
        ('fresh_episodes.csv','fresh_test',protocol['fresh_seeds'],['reference','candidate'])):
        df = pd.read_csv(out/name)
        start,end = protocol[split]
        expected = pd.MultiIndex.from_tuples(
            [(m,a,w,t,s) for m in seeds for a in arms for w,t in protocol['grid'] for s in range(start,end+1)],
            names=['model','arm','wind','turb','seed'])
        actual = pd.MultiIndex.from_frame(df[expected.names])
        if actual.duplicated().any() or len(actual)!=len(expected) or set(actual)!=set(expected):
            raise ValueError(f'Incomplete or duplicate paired grid: {name}')
        if not df.success.isin([0,1]).all() or not df.timeout.isin([0,1]).all() or ((df.success+df.timeout)>1).any():
            raise ValueError(f'Invalid terminal results: {name}')
        if not (df.postcontact_air_steps >= df.longest_postcontact_air_steps).all():
            raise ValueError('Invalid airborne durations')
        datasets[name] = dict(rows=len(df),sha256=sha(out/name))
    ranges=[set(range(protocol[s][0],protocol[s][1]+1)) for s in ('validation','historical_test','fresh_test')]
    if any(ranges[i]&ranges[j] for i in range(3) for j in range(i)):
        raise ValueError('Overlapping validation/test sets')
    return dict(status='passed',files=datasets)


def compare(df):
    result = paired(df,'candidate','reference')
    result['passed'] = bool(result['delta_pp'] >= 1.-1e-9 and result['ci95_pp'][0] > 0
        and sum(v>0 for v in result['by_model_pp'].values()) > len(result['by_model_pp'])/2
        and result['nominal_pp'] >= -3.-1e-9 and result['strong_pp'] >= -3.-1e-9
        and result['timeout_pp'] <= 3.+1e-9)
    return result


def main():
    p = argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True)
    a=p.parse_args();out=a.study
    checks=audit(out)
    lock=json.loads((out/'selected.json').read_text())
    protocol=json.loads((out/'protocol.json').read_text())
    validation=pd.read_csv(out/'validation.csv')
    lines=['# 横向力与转矩分通道补偿实验','',
        '动机来自 adaptive-v1 的独立测试：即使 W=0，T 从 0 增至 2，原模型停稳率也从 100% 降至 76.7%，新模型从 93.8% 降至 64.2%。这说明转动扰动值得单独检查，不能证明某个平滑参数造成失败。','',
        '本轮保持横向力通道、冻结 PPO、四动作、物理环境和终止标准不变，仅比较转矩通道的 EMA 系数与补偿增益。增益同时缩放转矩估计和角度跟踪反馈；其余设置完整沿用 adaptive-v1。首次触地仍永久关闭补偿。','',
        '## 验证与冻结','',
        '验证种子 610000–610019，原有 3 个模型、15 风况、6 组，共 5,400 回合。选择只使用此验证集，最高等权停稳率须通过无风/强组合风/超时保护；同分优先靠前方案。','',
        '| 方案 | 转矩 EMA 系数 | 转矩增益 | 验证停稳率 |','|---|---:|---:|---:|']
    scores=validation.groupby('arm').success.mean()
    for spec in protocol['candidates']:
        c=spec['config'];lines.append(f'| {spec["name"]} | {c["torque_alpha"]} | {c["torque_gain"]} | {scores[spec["name"]]:.2%} |')
    lines += ['',f'锁定候选：`{lock["selected"]["name"]}`，参数 `{lock["selected"]["config"]}`。',
        '最终测试分别使用 620000–620099 和 630000–630099；与验证集及 adaptive-v1 测试种子分离。原模型和新模型分别比较，不能跨批或跨测试集直接计算增益。','']
    results={};diagnostics=[]
    for name,title in [('episodes.csv','原有 3 个模型'),('fresh_episodes.csv','从头训练的 5 个模型')]:
        df=pd.read_csv(out/name);res=compare(df);results[name]=res
        lines += ['## '+title,'',
            '| 方案 | 15 风况平均停稳 | 无风 | 纯转动扰动 0/2 | 强组合风 20/2 | 超时 | 平均燃料 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for arm in ('reference','candidate'):
            d=df[df.arm==arm]
            lines.append(f'| {arm} | {d.success.sum()}/{len(d)}（{d.success.mean():.2%}） | '
                f'{d.query("wind==0 and turb==0").success.mean():.2%} | '
                f'{d.query("wind==0 and turb==2").success.mean():.2%} | '
                f'{d.query("wind==20 and turb==2").success.mean():.2%} | '
                f'{d.timeout.mean():.2%} | {d.fuel.mean():.2f} |')
        lo,hi=res['ci95_pp']
        per='，'.join(f'{k}: {v:+.2f}' for k,v in res['by_model_pp'].items())
        lines += ['',f'候选相对现有补偿：{res["delta_pp"]:+.2f} 个百分点，配对 bootstrap 95% 区间 [{lo:+.2f}, {hi:+.2f}]；按训练种子差值：{per}。',
            f'本批采用门槛：**{"通过" if res["passed"] else "未通过"}**。要求平均至少 +1 个百分点且区间下限大于零、过半训练种子改善，无风/强风下降及超时增加不超过 3 个百分点。','',
            '强组合风下，首触已入台却最终失败的回合：','',
            '| 方案 | 首触入台 | 其中失败 | 失败中再次腾空连续 ≥0.2 秒 | 失败触前横速中位数 | 失败触前倾角中位数 |',
            '|---|---:|---:|---:|---:|---:|']
        for arm in ('reference','candidate'):
            strong=df[(df.arm==arm)&(df.wind==20)&(df.turb==2)]
            pad=strong[strong.first_pad==1];bad=pad[pad.success==0]
            bounce=bad[bad.longest_postcontact_air_steps>=10]
            lines.append(f'| {arm} | {len(pad)}/{len(strong)} | {len(bad)}/{len(pad)} | '
                f'{len(bounce)}/{len(bad)} | {bad.precontact_vx.median():.3f} | '
                f'{np.degrees(bad.precontact_theta.median()):.1f}° |')
            for label,group in [('all',df[df.arm==arm]),('strong',strong)]:
                for first in (0,1):
                    for success in (0,1):
                        g=group[(group.first_pad==first)&(group.success==success)]
                        diagnostics.append(dict(cohort=str(df.cohort.iloc[0]),arm=arm,scope=label,
                            first_pad=first,success=success,n=len(g),
                            airborne_10=int((g.longest_postcontact_air_steps>=10).sum()),
                            median_vx=g.precontact_vx.median(),median_theta=g.precontact_theta.median(),
                            median_omega=g.precontact_omega.median(),timeouts=int(g.timeout.sum())))
        df.groupby(['arm','wind','turb']).agg(n=('success','size'),success=('success','sum'),
            rate=('success','mean'),timeout=('timeout','mean'),fuel=('fuel','mean')).to_csv(out/name.replace('episodes','grid'))
        lines += ['','腾空时间按 50 Hz 物理步计算，使用真实接触标志，未把单帧离地都当作有意义的反弹。分组结果用于定位问题；各组进入首触入台子集的回合不完全相同，不能据此断言反弹导致补偿收益变化。','']
    adopted=all(r['passed'] for r in results.values())
    lines += ['## 决定与边界','',
        ('两批均通过预设门槛，可以将锁定的分通道参数作为可选升级。' if adopted else
         '未同时通过两批预设门槛，保留 adaptive-v1 推荐设置。新分通道控制器与实验数据作为可复现候选保留，不修改默认方案。'),
        '',
        '- 本轮没有增加 PPO 训练步数，也未将在线估计器称为策略在线学习。原有 3 模型与 5 个随机初始化模型分别报告；后者仍包含两模型无风验证仅 80% 的收敛限制。',
        '- 停稳率区间按训练种子和环境种子双重重采样，保留 15 风况内的配对；样本只有 3/5 个独立模型，区间不覆盖校准器重新拟合的方差。',
        '- 首触后关闭补偿与自然离地后风重新作用之间可能存在控制空档；这里只补充计数，未验证“反弹后重启”是否有效，不能直接改为推荐控制规则。',
        '- 速度为 Gymnasium 归一化观测；成功仍为自然停稳、中心在平台内、双腿真实接地。没有以首触入台或回报替代成功。',
        '- 旧实验文件及其源码快照保持原样；本轮协议、源码与依赖哈希单独记录。','',
        '[协议](protocol.json) · [验证集](validation.csv) · [原模型测试](episodes.csv) · [新模型测试](fresh_episodes.csv) · [失败分层](diagnostics.csv)']
    pd.DataFrame(diagnostics).to_csv(out/'diagnostics.csv',index=False)
    summary=dict(adopted=adopted,selected=lock['selected'],cohorts=results,audit=checks)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
