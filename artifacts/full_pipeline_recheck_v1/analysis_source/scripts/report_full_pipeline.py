"""Report complete-pipeline replication and predeclared candidate rechecks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from lunarlander.study_full_pipeline import read,write,sha,audit_training,verify_sources,STAGES
from lunarlander.study_full_recheck import verify as verify_recheck
from lunarlander.paths import ROOT


def paired(data,candidate,baseline,comparisons=1):
    keys=['model','seed','wind','turb']
    a=data[data.arm==candidate].set_index(keys).sort_index()
    b=data[data.arm==baseline].set_index(keys).sort_index()
    if a.index.duplicated().any() or b.index.duplicated().any() or not a.index.equals(b.index):
        raise ValueError('Incomplete or duplicate paired episodes')
    delta=a.success-b.success
    matrix=delta.groupby(['model','seed']).mean().unstack()
    if matrix.isna().any().any():raise ValueError('Incomplete cluster matrix')
    values=matrix.to_numpy();rng=np.random.default_rng(12112026)
    models=rng.integers(values.shape[0],size=(20000,values.shape[0],1))
    episodes=rng.integers(values.shape[1],size=(20000,1,values.shape[1]))
    tail=2.5/comparisons
    lo,hi=np.percentile(100*values[models,episodes].mean(axis=(1,2)),[tail,100-tail])
    per=100*delta.groupby(level='model').mean()
    return dict(candidate=candidate,baseline=baseline,delta_pp=float(100*delta.mean()),
        ci_pp=[float(lo),float(hi)],ci_level=1-.05/comparisons,
        by_model_pp={str(k):float(v) for k,v in per.items()},positive_seeds=int((per>0).sum()),
        nominal_pp=float(100*delta.xs((0,0),level=['wind','turb']).mean()),
        strong_pp=float(100*delta.xs((20,2),level=['wind','turb']).mean()),
        timeout_pp=float(100*(a.timeout-b.timeout).mean()),
        recovered=int(((a.success==1)&(b.success==0)).sum()),regressed=int(((a.success==0)&(b.success==1)).sum()),
        recovered_prior_timeouts=int(((a.success==1)&(b.success==0)&(b.timeout==1)).sum()))


def decision(result,*,gain=1.,positive=3,nominal=3.,strong=3.,timeout=3.,eligible=True):
    return bool(eligible and result['delta_pp']>=gain-1e-9 and result['ci_pp'][0]>0 and result['positive_seeds']>=positive
                and result['nominal_pp']>=-nominal-1e-9 and result['strong_pp']>=-strong-1e-9 and result['timeout_pp']<=timeout+1e-9)


def matrix_audit(df,models,arms,grids,start,count):
    keys=['model','arm','wind','turb','seed']
    expected={(m,a,w,t,s) for m in models for a in arms for w,t in grids for s in range(start,start+count)}
    if df.duplicated(keys).any() or set(df[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Incomplete test grid')
    if not df.success.isin([0,1]).all() or ((df.success+df.timeout)>1).any():raise ValueError('Invalid outcome')


def cohort_table(lines,data,arms):
    lines+=['| 方案 | 15 风况平均停稳 | 无风 | 强组合风 20/2 | 超时 | 平均燃料 |',
            '|---|---:|---:|---:|---:|---:|']
    for arm in arms:
        d=data[data.arm==arm]
        lines.append(f'| {arm} | {d.success.mean():.2%} | {d.query("wind==0 and turb==0").success.mean():.2%} | '
                     f'{d.query("wind==20 and turb==2").success.mean():.2%} | {d.timeout.mean():.2%} | {d.fuel.mean():.2f} |')


def report_full(out):
    out=Path(out);p=verify_sources(out);audit=audit_training(out,calibrated=True)
    lock=read(out/'evaluation_lock.json');done=read(out/'evaluation_completed.json')
    if lock['new_pipeline']!=audit or lock['protocol_sha256']!=sha(out/'protocol.json'):raise ValueError('Changed frozen training inputs')
    for name,digest in lock['historical_reference'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Historical reference changed')
    if done['sha256']!=sha(out/'episodes.csv') or done['lock_sha256']!=sha(out/'evaluation_lock.json'):raise ValueError('Changed evaluated data')
    data=pd.read_csv(out/'episodes.csv');ft=p['final_test']
    for cohort,models in [('full',p['training_seeds']),('historical',ft['historical_seeds'])]:
        matrix_audit(data[data.cohort==cohort],models,ft['arms'],ft['grid'],ft['start'],ft['count'])
    fresh=data[data.cohort=='full'];primary=paired(fresh,'force_only','dual');secondary=paired(fresh,'force_only','none')
    primary['passed']=decision(primary,positive=p['acceptance']['positive_seeds_min'])
    secondary['passed']=decision(secondary,gain=3.,positive=p['acceptance']['positive_seeds_min'])
    lines=['# 完整训练链五种子复现','',
        '本轮从随机网络和空优化器开始，独立重建原有分阶段控制链；所有后续权重只来自对应的新种子。此前 fresh-ppo-v1 只重训基础 8 维 PPO，属于补偿迁移检查，不是完整方案复现。','',
        f'训练种子：{p["training_seeds"]}；每种子 {p["steps_per_seed"]:,} 步，合计 {audit["total_training_steps"]:,} 步。所有阶段按事前预算运行，未筛除弱种子，也未依据最终测试追加训练。','',
        '## 训练链与校准','',
        '| 阶段 | 每种子步数 | 输入及选点 |','|---|---:|---|']
    descriptions=['随机初始化；无风 original / legacy-v3，使用最后一步模型',
        '继承本种子无风模型；contact-v1 + goal-v1 + 均匀随机风，验证选点',
        '继承本种子 goal 模型；contact-v1 + focused-v1，验证选点',
        '继承本种子 focused 模型；friction-v1 + descent-v1，验证选点',
        '保留权重与优化器，8→10 维；条件短窗口，验证选点',
        '10 维短窗口加均匀近地姿态成本，验证选点；成为前段策略',
        '10→15 维保留原权重；训练阶段窗口策略，固定最后模型',
        '从同一个 15 维初始化出发，训练后段 D0；固定前段及窗口策略，固定最后模型']
    for spec,desc in zip(p['stages'],descriptions):lines.append(f'| {spec["name"]} | {spec["steps"]:,} | {desc} |')
    lines+=['','这条链包含历史部署模型继承的训练阶段，包括 legacy-v3 的无风预训练和后续引导。重建它不代表这些历史候选各自都已证实有效；最终评估统一使用 friction-v1 和自然目标区停稳定义。',
        '每个新种子都使用自身的新前段/窗口策略重新采集离线校准数据、独立拟合扰动观测器，不复用原有估计器权重。校准可使用模拟器风力标签，在线控制不能读取这些标签。补偿参数沿用已锁定设置，不在本次最终测试上重新调参。','',
        '## 新完整模型的配对结果','']
    cohort_table(lines,fresh,ft['arms'])
    for title,result in [('主要比较：仅横向力 vs 双通道',primary),('次要比较：仅横向力 vs 无补偿',secondary)]:
        lo,hi=result['ci_pp'];lines+=['',f'**{title}**：{result["delta_pp"]:+.2f} 个百分点，95% 双重聚类配对区间 [{lo:+.2f}, {hi:+.2f}]；{result["positive_seeds"]}/{len(p["training_seeds"])} 个种子改善；预设门槛：{"通过" if result["passed"] else "未通过"}。']
    lines+=['','主要比较要求 ≥1 个百分点、区间下限 >0、至少 3/5 种子改善，同时无风及强组合风下降不超过 3 个百分点、超时增幅不超过 3 个百分点。次要比较要求 ≥3 个百分点，不能替代主要比较的判定。','',
        '## 各新训练种子','', '| 种子 | 无补偿平均 | 双通道平均 | 仅横向力平均 | 仅横向力无风 | 仅横向力强组合风 |',
        '|---|---:|---:|---:|---:|---:|']
    for seed in p['training_seeds']:
        d=fresh[fresh.model==seed];rates=d.groupby('arm').success.mean();f=d[d.arm=='force_only']
        lines.append(f'| {seed} | {rates["none"]:.2%} | {rates["dual"]:.2%} | {rates["force_only"]:.2%} | '
                     f'{f.query("wind==0 and turb==0").success.mean():.2%} | {f.query("wind==20 and turb==2").success.mean():.2%} |')
    lines+=['','## 同一批新环境种子下的旧模型参考','']
    cohort_table(lines,data[data.cohort=='historical'],ft['arms'])
    lines+=['','原有 3 模型只作为单独报告的参考，未参与新模型训练或校准。两批训练随机种子、历史执行平台及校准样本组成不同；组间差值不是某单一改动的因果效果。',
        '校准器在新组内按训练种子独立拟合，原组使用历史共享校准器；区间重采样保留训练种子及环境种子聚类，仍只有五条独立新训练链。',
        '无风预训练和中间阶段成绩只用于按协议选点，不把过程奖励或首次触地当作最终成功。','',
        '[训练协议](protocol.json) · [完整逐回合数据](episodes.csv) · [逐风况汇总](grid.csv) · [训练审计](train_audit.json) · [校准审计](calibrate_audit.json)']
    data.groupby(['cohort','model','arm','wind','turb']).agg(n=('success','size'),success=('success','sum'),rate=('success','mean'),
        timeout=('timeout','mean')).to_csv(out/'per_model_grid.csv')
    data.groupby(['cohort','arm','wind','turb']).agg(n=('success','size'),success=('success','sum'),rate=('success','mean'),
        timeout=('timeout','mean')).to_csv(out/'grid.csv')
    summary=dict(primary=primary,secondary=secondary,episodes=len(data),training_steps=audit['total_training_steps'],
                 cohorts=data.groupby(['cohort','arm']).success.mean().unstack().to_dict('index'),smoke=p['smoke'])
    write(out/'summary.json',summary);(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    return summary


def report_recheck(out):
    out=Path(out);p,study=verify_recheck(out);baseaudit=audit_training(study,calibrated=True)
    selected=read(out/'selected.json');data=pd.read_csv(out/'test.csv');lock=read(out/'test_lock.json')
    if lock['pipeline']!=baseaudit or lock['protocol_sha']!=sha(out/'protocol.json') or lock['selection_sha']!=sha(out/'selected.json'):
        raise ValueError('Changed recheck test inputs')
    if selected['validation_sha']!=sha(out/'validation.csv'):raise ValueError('Changed recheck validation')
    for phase in ('validation','test'):
        d=pd.read_csv(out/f'{phase}.csv')
        matrix_audit(d,p['models'],p['candidates'],p['grid'],p[phase]['start'],p[phase]['count'])
        if read(out/f'{phase}_completed.json')['sha256']!=sha(out/f'{phase}.csv'):raise ValueError('Changed recheck data')
    results={}
    for arm in ('predict','settle','combined'):
        r=paired(data,arm,'baseline',comparisons=3)
        r['eligible']=arm in selected['eligible']
        r['passed']=decision(r,positive=p['adoption']['positive_seeds_min'],nominal=1.,timeout=1.,eligible=r['eligible'])
        results[arm]=r
    recommendation=next((a for a in p['adoption']['priority'] if results[a]['passed']),'baseline')
    # The postcontact gate must not change any trajectory before first contact.
    for a,b in [('settle','baseline'),('combined','predict')]:
        ka=data[data.arm==a].set_index(['model','wind','turb','seed']).sort_index()
        kb=data[data.arm==b].set_index(['model','wind','turb','seed']).sort_index()
        np.testing.assert_allclose(ka.first_step,kb.first_step,equal_nan=True,rtol=0,atol=0)
    lines=['# 完整训练后重新检查此前未采用的控制规则','',
        '此前未通过采用门槛，只能说明候选在当时模型和实验条件下证据不足。本轮换为从头重建的完整训练链和各自独立校准器，重新检验条件是否改变。参数沿用旧实验，不因本次最终成绩再调参。','',
        '固定比较：仅横向力补偿 baseline、0.08 秒触前预判 predict、稳定接地停止点火 settle，以及两者结合 combined。物理、奖励、成功定义及冻结 PPO 权重保持相同。','',
        '独立验证集先判定回归保护是否合格，再进行新种子的配对测试。三个候选使用 Bonferroni 调整后约 98.33% 的配对区间；收益至少 +1 个百分点、区间下限 >0、至少 3/5 种子改善，并通过无风/强风/超时保护，才按预先规定的优先级采用。','']
    cohort_table(lines,data,p['candidates'])
    lines+=['','| 候选 vs baseline | 平均差值（百分点） | 调整后区间 | 救回 / 新增失败 | 通过门槛 |',
            '|---|---:|---|---:|---|']
    for arm,r in results.items():
        lo,hi=r['ci_pp'];lines.append(f'| {arm} | {r["delta_pp"]:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {r["recovered"]} / {r["regressed"]} | {"是" if r["passed"] else "否"} |')
    lines+=['',f'本轮规则判定：**{recommendation}**。这是相对完整模型加仅横向力补偿的独立候选检查，不改写旧实验结论，也不把外部规则叫作 PPO 自主学会。',
        '全部停止点火组与各自对照的首次触地时刻相同，基线另逐风况核对与主方案控制器完全一致。回放可解释机制，不能代替完整样本成绩。',
        '本轮没有重训延长悬停或六动作策略；这两项改变训练任务/动作空间，仍需另立同预算训练对照，不能据本轮推断有效或无效。','',
        '[协议](protocol.json) · [验证集](validation.csv) · [最终配对测试](test.csv) · [逐风况汇总](grid.csv)']
    data.groupby(['arm','wind','turb']).agg(n=('success','size'),rate=('success','mean'),timeout=('timeout','mean')).to_csv(out/'grid.csv')
    summary=dict(recommendation=recommendation,comparisons=results,episodes=len(data),smoke=p['smoke'],first_contact_invariance=True)
    write(out/'summary.json',summary);(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--recheck',type=Path)
    a=p.parse_args();print(report_full(a.study))
    if a.recheck:print(report_recheck(a.recheck))


if __name__=='__main__':main()
