"""Paired effects of attitude-reward timing at a fixed 0.2 s window."""
import numpy as np
import pandas as pd
from lunarlander.study_hover_timing import OUT, TIMING_ARMS, SCENES

def main():
    d=pd.read_csv(OUT/'episodes.csv')
    strong=d.query("scenario=='combined_20_2'").set_index(['training_seed','seed'])
    nominal=d.query("scenario=='nominal'").groupby('arm').physical_pad_success.mean()
    labels={'short':'当前短悬停','uniform':'普遍施加','conditional':'条件施加'}
    lines=['# 四动作短悬停：姿态成本施加时机','',
           '每组使用相同的 0.2 秒悬停上限、四个离散动作及三个配对源模型。每模型新增 262,144 步，验证选模后冻结权重，再以全新环境种子评估 3,600 回合。姿态成本独立于悬停窗口，只在首次触地前的下降段施加。两个姿态组共用高度权重与角度、角速度成本，条件组另外按离台中心距离及向外速度衰减。因此比较同时包含成本发生位置与累计施加强度的改变。','',
           '| 方案 | 无风 | 主风 | 纯强风 | 强组合风 |',
           '| --- | ---: | ---: | ---: | ---: |']
    for arm in TIMING_ARMS:
        g=d[d.arm==arm]
        counts=g.groupby('scenario').physical_pad_success.sum()
        lines.append('| '+labels[arm]+' | '+' | '.join(f'{counts[s]}/300' for s in SCENES)+' |')
    lines+=['','## 强组合风配对结果','',
            '| 差值 | 停稳差（百分点） | 配对 bootstrap 95% 区间 | 种子 42/43/44 | 无风差 | 超时差 |',
            '| --- | ---: | --- | --- | ---: | ---: |']
    for a,b in [('uniform','short'),('conditional','short'),('conditional','uniform')]:
        u=strong[strong.arm==a]; v=strong[strong.arm==b]
        diff=(u.physical_pad_success-v.physical_pad_success).unstack().to_numpy()
        rng=np.random.default_rng(84231)
        i=rng.integers(3,size=(10000,3,1)); j=rng.integers(100,size=(10000,1,100))
        low,high=np.percentile(100*diff[i,j].mean(axis=(1,2)),[2.5,97.5])
        per=np.rint(diff.mean(axis=1)*100).astype(int)
        lines.append(f'| {labels[a]} − {labels[b]} | {diff.mean()*100:+.1f} | [{low:.1f}, {high:.1f}] | {per.tolist()} | {100*(nominal[a]-nominal[b]):+.1f} | {100*(u.timeout-v.timeout).mean():+.1f} |')
    lines+=['','## 机制检查','',
            '| 组 | 首触入台数 | 入台后最终停稳 | 接触前绝对倾角中位数 | 绝对角速度中位数 | y=.30 覆盖 | 机身偏差均值 | 向外漂比例 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for arm in TIMING_ARMS:
        g=strong[strong.arm==arm]; pad=g[g.first_contact_points_in_pad==1]
        lines.append(f'| {labels[arm]} | {len(pad)}/300 | {pad.physical_pad_success.sum()}/{len(pad)} | {np.degrees(g.first_contact_angle.abs().median()):.1f}° | {g.omega_contact.median():.3f} | {g.x30.count()}/300 | {g.x30.mean():.3f} | {100*g.out30.mean():.1f}% |')
    lines+=['','采用门槛沿用强组合风提高至少 5 个百分点、至少两个种子改善、无风下降及强组合风超时增加均不超过 3 个百分点。区间同时重采样训练种子和环境种子；仅有三个训练种子。首触入台后的比较按各组实际入台回合统计。','',
            '[协议](protocol.json) · [冻结模型](frozen.json) · [逐回合结果](episodes.csv)']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':
    main()
