from lunarlander.study_probe import OUT,ARMS
import numpy as np
import pandas as pd

def interval(table):
    a=table.to_numpy()
    rng=np.random.default_rng(2008)
    i=rng.integers(a.shape[0],size=(10000,a.shape[0],1))
    j=rng.integers(a.shape[1],size=(10000,1,a.shape[1]))
    return np.quantile(a[i,j].mean(axis=(1,2)),[.025,.975])

def main():
    d=pd.read_csv(OUT/'episodes.csv'); s=pd.read_csv(OUT/'sensing.csv')
    lines=['# 0.2 秒缓降探风与正常下降估计','',
           '初始模型、奖励、45 厘高度阈值（归一化 y=0.45）、风场、预算和配对单位见[协议](protocol.json)。每个策略使用固定预算最后一次更新的模型。表中 F、τ 为模拟器外力、转矩量纲，两个通道分别比较。','',
           '| 窗口 | 完整窗口 | 平均高度损失 | 窗内 F MAE | 窗内 τ MAE | 未来五步 F MAE | 未来五步 τ MAE |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    lines[2]=lines[2].replace('45 厘高度阈值（归一化 y=0.45）','归一化高度阈值 y=0.45')
    for mode,g in s.groupby('mode'):
        errors=[(g[k]-g[k+target]).abs().mean() for target in ('_true','_future') for k in ('F','torque')]
        lines.append(f'| {mode} | {(g.n==10).sum()}/{len(g)} | {g.loss.mean():.5f} | '+' | '.join(f'{x:.4f}' for x in errors)+' |')
    for target in ('_true','_future'):
        for k in ('F','torque'):
            g=s.assign(err=(s[k]-s[k+target]).abs())
            wide=g.pivot(index=['model','seed','wind','turb'],columns='mode',values='err').dropna()
            dif=(wide.H0-wide.D0).groupby(['model','seed']).mean().unstack()
            lo,hi=interval(dif)
            lines.append(f'\n{target[1:]} {k} 同时有效的 {len(wide)} 对窗口，H−D 平均绝对误差差值 {dif.mean().mean():+.4f}，配对 95% 区间 [{lo:.4f}, {hi:.4f}]。')
    lines+=['','## 独立测试','',
           '| 组 | 目标区停稳 | 无风 | 20/2 | 超时率 | 平均发动机成本 | 完整窗口覆盖 | 首触入台率 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for a in ARMS:
        g=d[d.arm==a]
        rates=[g.query('wind==0 and turb==0').success.mean(),g.query('wind==20 and turb==2').success.mean(),g.timeout.mean()]
        lines.append(f'| {a} | {g.success.sum()}/{len(g)} ({g.success.mean():.2%}) | '+' | '.join(f'{r:.2%}' for r in rates)+f' | {g.fuel.mean():.2f} | {g.complete.mean():.2%} | {g.first_pad.fillna(0).mean():.2%} |')
    block=d.groupby(['model','seed','arm']).success.mean().unstack()
    lines+=['','| 对照 | 等权差值（百分点） | 配对 95% 区间 | 种子 42、43、44 |','| --- | ---: | --- | --- |']
    diffs={f'{a}−{b}':block[a]-block[b] for a,b in [('H1','D1'),('D1','D0'),('H1','H0'),('H0','D0'),('H1','D0')]}
    diffs['交互项']=diffs['H1−H0']-diffs['D1−D0']
    for label,v in diffs.items():
        z=v.unstack()*100
        lo,hi=interval(z)
        lines.append(f'| {label} | {z.mean().mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | '+', '.join(f'{v:+.2f}' for v in z.mean(axis=1))+' |')
    lines+=['','每组 4,500 回合。配对区间按训练种子与环境种子双向重采样，保留 15 个风况格的配对；三个训练种子的区间仅为初步估计。','',
            '[估风窗口原始记录](sensing.csv) · [着陆逐回合记录](episodes.csv) · [最终模型清单](frozen.json)']
    d.groupby(['wind','turb','arm']).success.mean().unstack().to_csv(OUT/'grid.csv')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
