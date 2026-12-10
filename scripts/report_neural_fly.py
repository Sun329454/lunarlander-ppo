"""Pair Neural-Fly adaptation variants by model, disturbance grid and test seed."""
import numpy as np
import pandas as pd
from lunarlander.study_neural_fly import OUT
from scripts.report_active_probe import interval

def main():
    data=pd.read_csv(OUT/'episodes.csv')
    arms=['D0','constant','prediction','composite']
    lines=['# Neural-Fly 自适应着陆实验','',
        '从原仓库加载 Phi_Net 和 H_Net_CrossEntropy，在本地模拟器数据上重新训练。以风场格为域，用短轨迹内的支撑样本求岭回归系数、查询样本计算力预测损失，并对抗训练域分类器。标签只用于离线学习；部署时用无风动作模型的速度残差构成力观测。在线根据预测残差递推低维系数，并在复合模式加入横向位置/速度、倾角/角速度的跟踪误差。估计的扰动修正姿态与速度参考，由已冻结 D0 的 PPO 分配四种发动机动作，首次接触后完全关闭补偿。这里实现的是 LunarLander 的离散参考补偿器，原论文的连续控制律及其稳定性证明不能直接迁移。','',
        '| 组 | 目标区停稳 | 无风 | 强组合风 20/2 | 超时 | 燃料成本 | 每回合动作被补偿改变的步数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for a in arms:
        g=data[data.arm==a]
        lines.append(f'| {a} | {g.success.sum()}/{len(g)} ({g.success.mean():.2%}) | {g.query("wind==0 and turb==0").success.mean():.2%} | {g.query("wind==20 and turb==2").success.mean():.2%} | {g.timeout.mean():.2%} | {g.fuel.mean():.2f} | {g.changed.mean():.1f} |')
    panel=data.groupby(['model','seed','arm']).success.mean().unstack()
    lines+=['','| 配对对照 | 等权差（百分点） | 95% 区间 | 三个模型种子差值 |',
            '| --- | ---: | --- | --- |']
    for u,v in [('composite','D0'),('prediction','D0'),('constant','D0'),('composite','prediction'),('composite','constant')]:
        diff=100*(panel[u]-panel[v]).unstack()
        lo,hi=interval(diff)
        lines.append(f'| {u} − {v} | {diff.mean().mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | '+', '.join(f'{x:+.2f}' for x in diff.mean(axis=1))+' |')
    lines+=['','D0 为正常下降基线；constant 使用常数基与复合更新；prediction 使用学习基、仅预测误差；composite 同时使用学习基和复合更新。增益在独立验证集选定后对三个补偿器固定。三次策略训练种子共享同一离线表征，区间未计入重新训练表征的方差。','',
            '[协议](protocol.json) · [验证选参](selected.json) · [逐回合结果](episodes.csv) · [逐风况结果](grid.csv) · [官方仓库](https://github.com/aerorobotics/neural-fly)']
    data.groupby(['wind','turb','arm']).success.mean().unstack().to_csv(OUT/'grid.csv')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__': main()
