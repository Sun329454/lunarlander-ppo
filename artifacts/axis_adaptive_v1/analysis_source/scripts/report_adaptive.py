"""Auditable paired summaries, with model/episode clusters retained."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lunarlander.study_probe import sha


def paired(data, candidate, baseline='D0'):
    key=['model','seed','wind','turb']
    a=data[data.arm==candidate].set_index(key)
    b=data[data.arm==baseline].set_index(key)
    if a.index.duplicated().any() or b.index.duplicated().any() or set(a.index)!=set(b.index):
        raise ValueError('Missing or duplicate matched episodes')
    d=(a.success-b.success).sort_index()
    # One environment seed is shared by all grid cells and models; resample that
    # cluster, not the 15 cells as independent observations.
    table=d.groupby(['model','seed']).mean().unstack()
    if table.isna().any().any():
        raise ValueError('Incomplete model/episode matrix')
    matrix=table.to_numpy()
    rng=np.random.default_rng(112026)
    i=rng.integers(matrix.shape[0],size=(10000,matrix.shape[0],1))
    j=rng.integers(matrix.shape[1],size=(10000,1,matrix.shape[1]))
    lo,hi=np.percentile(100*matrix[i,j].mean(axis=(1,2)),[2.5,97.5])
    nominal=d.xs((0,0),level=['wind','turb']).mean()*100
    strong=d.xs((20,2),level=['wind','turb']).mean()*100
    timeout=(a.timeout-b.timeout).mean()*100
    per=100*d.groupby(level='model').mean()
    # Integer-count comparison prevents exact thresholds failing by roundoff.
    adopt=(100*int(d.sum()) >= 3*len(d) and int((per>0).sum()) >= (len(per)+1)//2
           and nominal >= -3.0000001 and strong >= -3.0000001 and timeout <= 3.0000001)
    return dict(delta_pp=float(100*d.mean()), ci95_pp=[float(lo),float(hi)],
                by_model_pp={str(k):float(v) for k,v in per.items()},
                nominal_pp=float(nominal), strong_pp=float(strong), timeout_pp=float(timeout),
                passed=bool(adopt))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--study',type=Path,required=True)
    a=p.parse_args(); out=a.study
    selected=json.loads((out/'selected.json').read_text())['selected']
    lines=['# 在线补偿与独立训练验证','',
           '保持物理环境、奖励、冻结 PPO 权重和四个动作不变，只比较动作前的补偿输入。成功仍指自然停稳、中心在平台内且双腿真实接地。', '',
           f'验证集锁定方案：`{selected["name"]}`；参数 `{json.dumps(selected["config"],ensure_ascii=False)}`。测试集不参与选参。', '',
           'EMA 候选把完成动作后的速度残差进行指数平滑，扰动估计与横向/姿态纠偏反馈分开；限幅、等待三个有效采样后启用、近地逐步撤去倾角参考偏移、首次触地后永久关闭。历史 constant 对照保持原复合更新。两者都是冻结 PPO 的外部补偿器，不称为 PPO 在线学习或 Neural-Fly 原控制律。','']
    results={}
    for file,title in [('episodes.csv','原有 D0 模型'),('fresh_episodes.csv','五个从头训练模型')]:
        if not (out/file).exists():
            continue
        data=pd.read_csv(out/file)
        models=sorted(map(int,data.model.unique()))
        lines += ['## '+title,'',
                  f'训练种子 {models}，每组 {len(data[data.arm=="D0"]):,} 回合。15 个风力/湍流组合等权，每模型每场景 100 个配对测试种子。','',
                  '| 方案 | 最终停稳 | 无风 | 强组合风 20/2 | 超时 | 燃料成本 | 首触入台后停稳 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for arm in ('D0','constant','selected'):
            g=data[data.arm==arm]; pad=g[g.first_pad==1]
            lines.append(f'| {arm} | {g.success.sum()}/{len(g)}（{g.success.mean():.2%}） | '
                         f'{g.query("wind==0 and turb==0").success.mean():.2%} | '
                         f'{g.query("wind==20 and turb==2").success.mean():.2%} | '
                         f'{g.timeout.mean():.2%} | {g.fuel.mean():.2f} | {pad.success.sum()}/{len(pad)} |')
        result=paired(data,'selected')
        results[file]=dict(input_sha256=sha(out/file),**result)
        comparison=paired(data,'selected','constant')
        results[file]['vs_constant']=comparison
        lo,hi=result['ci95_pp']
        per=', '.join(f'{k}: {v:+.2f}' for k,v in result['by_model_pp'].items())
        lines += ['', f'选定方案较 D0：{result["delta_pp"]:+.2f} 个百分点，配对 bootstrap 95% 区间 [{lo:+.2f}, {hi:+.2f}]；各训练种子差值（百分点）{per}。',
                  f'预设工程门槛：**{"通过" if result["passed"] else "未通过"}**。整体至少 +3 个百分点，至少过半训练种子改善，无风/强组合风损失及超时增加均不超过 3 个百分点。', '']
        clo,chi=comparison['ci95_pp']
        lines += [f'较旧常数基补偿：{comparison["delta_pp"]:+.2f} 个百分点，95% 区间 [{clo:+.2f}, {chi:+.2f}]。新方案与旧补偿的差异单独报告，不把较无补偿的收益当作较旧补偿的收益。','']
        data.groupby(['arm','wind','turb']).agg(n=('success','size'),success=('success','sum'),
            success_rate=('success','mean'),timeout=('timeout','mean'),fuel=('fuel','mean')).to_csv(out/(file.replace('episodes','grid')))
    lines += ['## 解释范围','',
              '- 原有 D0 是 15 维观测，并包含原有前段/窗口策略；从头训练组是当前默认的 8 维 goal-v1 PPO，各训练 2,097,152 步，随机网络和空优化器起步。两批分开报告，不跨批计算算法增益。',
              '- 从头训练仅使用独立验证集选检查点，补偿参数直接沿用原有模型验证集的选择；未用新模型测试结果重新调参。',
              '- 五个从头训练模型中有两个的无风验证成功率为 80%，低于 90% 验证门槛；按既定回退规则选模并完整保留，未剔除较弱种子。本组用于检验补偿迁移，不声称从头训练已全部充分收敛。',
              '- 区间同时重采样训练种子和环境种子，保留风况配对；3/5 个模型仍属有限样本。估计器沿用同一份离线校准，未覆盖重新训练校准器的方差。',
              '- 更高最终停稳率不等于每次触地更柔和。首触、接触前姿态、横向误差及燃料数据一并保留；各组首触入台子样本不同，不据此作因果归因。',
              '- 参数修改、增加训练步数或更换环境后需新协议和新测试集；不能把这次结果当作所有模型的保证。','',
              '执行时的源码保存在 `source/`，原协议和哈希不改写。实验结束后仅扩展新队列路径参数和只读核验入口，未改变补偿公式、选参或数据；新实验必须使用新目录，执行前仍校验当前源码。','',
              '[协议](protocol.json) · [验证选择](selected.json) · [原模型测试](episodes.csv) · [从头训练测试](fresh_episodes.csv) · [视频](demos/index.html)']
    (out/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
