"""One clear comparison of the existing five models' control alternatives."""
import argparse
import html
from pathlib import Path
import numpy as np
import pandas as pd

from lunarlander.paths import ROOT
from lunarlander.study_full_pipeline import read,write,sha
from lunarlander.study_control_benchmark import verify,audit,input_lock
from scripts.report_full_pipeline import paired,matrix_audit


NAMES={
    'D0':'基础策略：无在线补偿',
    'nf_constant':'同学原版：常数基补偿',
    'nf_prediction':'同学原版：Neural-Fly 预测更新',
    'nf_composite':'同学原版：Neural-Fly 复合更新',
    'ema_dual':'自行实现：在线残差补偿（双通道）',
    'ema_force':'自行实现：仅横向力补偿',
    'force_predict':'仅横向力＋触地前预判',
    'force_settle':'仅横向力＋稳定接地停火（当前方案）',
    'force_combined':'仅横向力＋预判＋停火',
    'none_settle':'无补偿＋稳定接地停火',
    'nf_settle':'Neural-Fly 复合更新＋接地停火',
}
CONTRASTS=[
    ('nf_constant','D0','常数基补偿'),('nf_prediction','D0','原版网络预测补偿'),
    ('nf_composite','D0','原版网络复合补偿'),('nf_composite','nf_prediction','加入复合跟踪更新'),
    ('ema_dual','nf_composite','自行实现替换原网络'),('ema_force','ema_dual','关闭额外转矩补偿'),
    ('ema_force','D0','自行实现补偿总效果'),('ema_force','nf_composite','最终补偿与原网络直接比较'),
    ('force_settle','ema_force','增加稳定接地停火'),('force_predict','ema_force','增加触地前预判'),
    ('force_combined','ema_force','预判与停火组合'),('none_settle','D0','无补偿时增加停火'),
    ('nf_settle','nf_composite','原版网络补偿下增加停火'),('force_settle','D0','当前两项改进合计'),
]


def audit_results(out):
    out=Path(out);base,p=verify(out);models=audit(out)
    study=ROOT/base['study']
    if models['pipeline']!=read(study/'evaluation_lock.json')['new_pipeline']:
        raise ValueError('Models differ from the first previously quoted experiment')
    if models['pipeline']!=read(ROOT/'artifacts/full_pipeline_recheck_v1/test_lock.json')['pipeline']:
        raise ValueError('Models differ from the second previously quoted experiment')
    lock=input_lock(out);lock['selected_gain_sha']=sha(out/'selected_gain.json')
    if read(out/'test_lock.json')!=lock:raise ValueError('Evaluated inputs changed')
    selected=read(out/'selected_gain.json')
    if selected['validation_sha']!=sha(out/'validation.csv') or selected['protocol_sha']!=sha(out/'control_protocol.json'):
        raise ValueError('Gain selection changed')
    for phase in ('validation','test'):
        done=read(out/f'{phase}_completed.json')
        if done['sha256']!=sha(out/f'{phase}.csv') or done['lock_sha']!=sha(out/f'{phase}_lock.json'):
            raise ValueError('Frozen data or lock changed')
    data=pd.read_csv(out/'test.csv');arms=['D0']+list(p['controls'])
    matrix_audit(data,base['training_seeds'],arms,base['grid'],base['test']['start'],base['test']['count'])
    if data.groupby(['wind','turb','seed']).initial_hash.nunique().max()!=1:raise ValueError('Initial condition mismatch')
    for a,b in [('force_settle','ema_force'),('force_combined','force_predict'),('none_settle','D0'),('nf_settle','nf_composite')]:
        x=data[data.arm==a].set_index(['model','wind','turb','seed']).sort_index()
        y=data[data.arm==b].set_index(['model','wind','turb','seed']).sort_index()
        for key in ('first_step','first_vx','first_vy','first_angle','first_omega','first_pad'):
            np.testing.assert_allclose(x[key],y[key],rtol=0,atol=0,equal_nan=True)
    return base,p,data,arms


def summarize(data,arms):
    rows=[]
    for arm in arms:
        d=data[data.arm==arm]
        rows.append(dict(arm=arm,name=NAMES[arm],episodes=len(d),average=100*d.success.mean(),
            nominal=100*d.query('wind==0 and turb==0').success.mean(),
            force20=100*d.query('wind==20 and turb==0').success.mean(),
            torque2=100*d.query('wind==0 and turb==2').success.mean(),
            strong=100*d.query('wind==20 and turb==2').success.mean(),
            timeout=100*d.timeout.mean(),fuel=d.fuel.mean()))
    return pd.DataFrame(rows)


def table_lines(table):
    lines=['| 方案 | 15 风况平均 | 无风 | 横风 20/0 | 扰动 0/2 | 强组合 20/2 | 超时 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in table.itertuples():
        lines.append(f'| {r.name} | {r.average:.2f}% | {r.nominal:.2f}% | {r.force20:.2f}% | {r.torque2:.2f}% | {r.strong:.2f}% | {r.timeout:.2f}% |')
    return lines


def make_html(out,table,comparisons,base):
    cols=[('name','方案'),('average','平均成功率'),('nominal','无风'),('force20','横风 20/0'),('torque2','扰动 0/2'),('strong','强组合 20/2'),('timeout','超时率')]
    rows=[]
    for r in table.to_dict('records'):
        cells=''.join('<td>'+html.escape(r[k])+'</td>' if k=='name' else f'<td>{r[k]:.2f}%</td>' for k,_ in cols)
        rows.append(f'<tr data-score="{r["average"]}">{cells}</tr>')
    delta=[]
    for c in comparisons:
        lo,hi=c['ci_pp'];delta.append('<tr><td>'+html.escape(c['question'])+'</td><td>'+html.escape(NAMES[c['baseline']])+f'</td><td>{c["delta_pp"]:+.2f}</td><td>[{lo:+.2f}, {hi:+.2f}]</td><td>{c["ci_level"]:.2%}</td><td>{c["positive_seeds"]}/{len(base["training_seeds"])}</td></tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>补偿与接地控制统一比较</title>
<style>body{font:16px Arial,"Microsoft YaHei",sans-serif;color:#111;margin:32px;line-height:1.6}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #bbb;padding:8px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#eee}a{color:#174a78}button{padding:8px;margin:8px 0}p{max-width:1200px}.scroll{overflow:auto}</style>
<h1>补偿与接地控制：统一种子比较</h1>'''
    if base['smoke']:page+='<p><b>流程检查，不能作为正式性能结论。</b></p>'
    page+=f'<p>共用已有完整训练模型 {base["training_seeds"]}，PPO 权重与残差校准器均未改变。共用测试种子 {base["test"]["start"]}–{base["test"]["start"]+base["test"]["count"]-1}，15 个风况等权平均，统一高摩擦和自然平台停稳判据。正式每个方案 7,500 回合。</p>'
    page+='<p><a href="report.md">完整说明</a> · <a href="summary.csv">总表 CSV</a> · <a href="grid.csv">15 个风况</a> · <a href="per_model.csv">五种子明细</a> · <a href="comparisons.csv">配对比较</a> · <a href="test.csv">逐回合数据</a> · <a href="wind_grid.png">风况图</a></p>'
    page+='<button id="sort">按平均成功率排序</button><div class="scroll"><table id="results"><thead><tr>'+''.join('<th>'+label+'</th>' for _,label in cols)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
    page+='<h2>每项改动的直接效果</h2><p>单位为百分点。四项主要比较使用 98.75% 多重比较校正区间，其他为探索性 95% 区间。所有差值来自同一批配对回合。</p><div class="scroll"><table><tr><th>改动</th><th>直接对照</th><th>平均差值</th><th>配对区间</th><th>区间水平</th><th>改善种子</th></tr>'+''.join(delta)+'</table></div>'
    page+='''<script>document.querySelector('#sort').onclick=()=>[...document.querySelectorAll('#results tbody tr')].sort((a,b)=>+b.dataset.score-+a.dataset.score).forEach(r=>document.querySelector('#results tbody').append(r));</script></html>'''
    (out/'comparison.html').write_text(page,encoding='utf-8')


def report(out):
    out=Path(out);base,p,data,arms=audit_results(out);table=summarize(data,arms)
    table.to_csv(out/'summary.csv',index=False,encoding='utf-8-sig')
    data.groupby(['arm','wind','turb']).agg(episodes=('success','size'),success_rate=('success','mean'),timeout_rate=('timeout','mean'),fuel=('fuel','mean')).to_csv(out/'grid.csv')
    data.groupby(['model','arm']).agg(success_rate=('success','mean'),timeout_rate=('timeout','mean'),fuel=('fuel','mean')).to_csv(out/'per_model.csv')
    data.groupby(['model','arm','wind','turb']).agg(episodes=('success','size'),success_rate=('success','mean'),timeout_rate=('timeout','mean')).to_csv(out/'per_model_grid.csv')
    primary={tuple(x) for x in p['primary_comparisons']};comparisons=[];flat=[]
    for a,b,question in CONTRASTS:
        result=paired(data,a,b,comparisons=4 if (a,b) in primary else 1)
        result.update(question=question,primary=(a,b) in primary);comparisons.append(result)
        row={k:v for k,v in result.items() if k not in ('by_model_pp','ci_pp')}
        row.update(ci_lower=result['ci_pp'][0],ci_upper=result['ci_pp'][1],**{'seed_'+k:v for k,v in result['by_model_pp'].items()});flat.append(row)
    pd.DataFrame(flat).to_csv(out/'comparisons.csv',index=False,encoding='utf-8-sig')
    per=data.groupby(['model','arm']).success.mean().unstack().reindex(columns=arms)
    lines=['# 补偿与接地控制：统一种子比较','']
    if base['smoke']:lines+=['**流程检查数据，不作为正式性能结论。**','']
    lines += ['本轮只比较补偿与接地控制，不重新训练奖励、风采样或悬停方案。所有行使用已有完整训练的五个 PPO 模型 201–205；权重及各自的残差校准器与此前两组报告完全一致，已逐文件核对哈希。',
        f'统一环境种子：{base["test"]["start"]}–{base["test"]["start"]+base["test"]["count"]-1}。横风 0/5/10/15/20 × 转矩扰动 0/1/2，共 15 风况等权平均。正式每方案 5 × 100 × 15 = 7,500 回合；11 方案共 82,500 回合。',
        '环境统一 friction-v1：地面和脚部摩擦系数 2。成功必须自然停稳、无机身碰撞/越界、中心在平台范围、双脚实际接地；超时不算成功。','',
        '## 同一基础策略的控制迭代','']
    chain=['D0','nf_composite','ema_dual','ema_force','force_settle']
    lines+=table_lines(table.set_index('arm').loc[chain].reset_index())
    lines+=['','这五行共用完全相同的 PPO 权重和残差校准器，只改变在线控制。不能再把旧测试集的 85.29% 与另一测试集的 82.37% 横向比较；本表所有数字来自同一次统一测试。','',
        '## 全部控制方案','']+table_lines(table)
    lines+=['','原版网络的 prediction 只使用预测误差更新；composite 还加入跟踪误差。自行实现双通道使用残差滤波并分离跟踪反馈；仅横向力版本关闭额外角速度补偿。预判为原有 0.08 秒设置；停火为连续五帧双脚接地、平台内且速度/角度稳定时选 action 0，失稳后交还 PPO。没有强制锁定物理位置或提前判成功。','',
        '## 改动相对直接对照的效果','', '| 改动 | 候选 vs 对照 | 平均差值（百分点） | 配对区间 | 改善种子 | 救回 / 新增失败 |', '|---|---|---:|---|---:|---:|']
    for c in comparisons:
        lo,hi=c['ci_pp'];level='98.75%' if c['primary'] else '95%'
        lines.append(f'| {c["question"]} | {c["candidate"]} vs {c["baseline"]} | {c["delta_pp"]:+.2f} | {level} [{lo:+.2f}, {hi:+.2f}] | {c["positive_seeds"]}/{len(base["training_seeds"])} | {c["recovered"]} / {c["regressed"]} |')
    lines+=['','四个主要比较沿迭代路线预先固定：原版复合补偿 vs 无补偿、自行实现双通道 vs 原版复合、仅横向力 vs 双通道、稳定接地停火 vs 仅横向力；使用 Bonferroni 校正的 98.75% 区间。其余为探索性 95% 区间。',
        '区间使用 20,000 次配对 bootstrap，同时按训练模型和环境种子交叉重采样，15 个风况整组保留。不把 7,500 回合当成 7,500 个独立训练样本。Neural-Fly 的表征网络按原实现由五个模型共用；这些区间以该已拟合表征为条件，不覆盖表征重新训练的不确定性。','',
        '## 五个训练种子的平均成功率','', '| 训练种子 | 无补偿 | 原版复合补偿 | 自行实现双通道 | 仅横向力 | 仅横向力＋停火 |','|---|---:|---:|---:|---:|---:|']
    for seed,row in per.iterrows():lines.append('| '+str(seed)+' | '+' | '.join(f'{row[a]:.2%}' for a in chain)+' |')
    selected=read(out/'selected_gain.json')
    lines+=['','## 原版网络如何与现有五个模型对齐','',
        '保留同学原版 Phi_Net / H_Net_CrossEntropy、support/query 拟合、复合更新、18 个 epoch 和网络初始化种子 907；将模型 201–205 的轨迹合并，按原实现重新拟合一套共享表征网络，不拿旧三模型的网络权重直接套用。PPO 和已有残差校准器均不训练、不替换。各模型的离线轨迹保存于 neural_basis，网络拟合记录保存于 shared_basis。',
        f'表征拟合使用 {base["representation"]["start"]} 起的环境种子；增益验证使用 {base["controller_validation"]["start"]} 起的另一批种子。原版各补偿臂共用验证选出的增益 {selected["gain"]:g}，搜索范围为 0.5/1/2；自行实现补偿参数沿用已固定设置。最终测试不参与拟合或选参。',
        '数值修正：原版单精度正规方程在这批五模型轨迹上报矩阵奇异。正式测试前改为双精度增广 QR，仍求解同一个 ridge=0.02 的最小二乘目标，未改网络、训练轮数、目标或超参数。这是原版控制逻辑的数值稳定实现，不宣称逐位复现旧训练。',
        '真实风力只在离线表征拟合时作为标签使用；在线控制只看已经发生的状态转移，不读取模拟器真实风力或未来状态。',
        '已逐回合核对各方案初始状态、地形及风场相位一致；四组加/不加停火的首次触地时刻、触地前速度、倾角及角速度完全相同。当前应用仍沿用用户已启用的仅横向力＋稳定接地停火配置，本实验不自动替换部署模型。','',
        '[交互总表](comparison.html) · [总表 CSV](summary.csv) · [全部风况](grid.csv) · [五种子明细](per_model.csv) · [配对比较](comparisons.csv) · [逐回合数据](test.csv) · [模型哈希](model_lock.json) · [协议](protocol.json)',
        '[Neural-Fly 原始实现](https://github.com/aerorobotics/neural-fly/blob/0ed50246b1f1db194e8f0726749351636d3501bf/mlmodel.py)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    make_html(out,table,comparisons,base)
    write(out/'summary.json',dict(smoke=base['smoke'],episodes=len(data),arms=arms,comparisons=comparisons,
        gain=selected['gain'],audit=dict(same_models_as_both_prior_experiments=True,complete_pairing=True,identical_initial_states=True,first_contact_invariance=True)))
    print(table[['arm','average','nominal','strong','timeout']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args();report(a.output)
