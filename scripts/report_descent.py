"""Rebuild the concise Chinese study report from saved evaluation evidence."""
import argparse
from pathlib import Path
import pandas as pd
from lunarlander.study_reward import read_json


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--study',type=Path,required=True)
    root=parser.parse_args().study.resolve()
    p=read_json(root/'protocol.json'); result=read_json(root/'evaluation'/'analysis.json')
    summary=pd.read_csv(root/'evaluation'/'aggregate.csv').set_index(['scenario','group'])
    names={'nominal':'无风','wind':'主风场 15/1.5','wind_only_20':'纯风 20','combined_20_2':'强组合风 20/2'}
    lines=['# 稳定后下降引导：descent-v1','',
        '这是奖励引导的 PPO 候选版本：仍由 PPO 独立选择四个离散动作，不接管发动机、不读取风力真值、不添加历史输入，不强制固定悬停时长。',
        '根据当前偏移、横向漂移和旋转速度连续调整参考高度与下降速度；状态已稳定时允许直接下降。reference 是外部诊断标签，不是模型内部阶段。','',
        '## 实验设计','',
        f'双方均在 friction-v1 高摩擦环境使用 focused-v1 风分布。每个训练种子从同一个旧 focused-v1 检查点及优化器继续训练，各新增 {p["additional_steps_per_run"]:,} 步；训练种子为 {p["training_seeds"]}。',
        '对照使用 goal-v1；候选使用 descent-v1。PPO 网络、优化器参数、训练预算和模型选择规则相同。',
        f'验证种子 {p["validation"]["seed_start"]} 起连续 {p["validation"]["episodes"]} 个，只用于选模型；最终测试种子 {p["test"]["seed_start"]} 起连续 {p["test"]["episodes"]} 个，四个场景共 {result["episodes"]:,} 回合。',
        '测试前已冻结模型与参数；没有根据测试结果重选检查点。成功仍定义为最后自然停稳、无碰撞/越界、中心在平台内且双腿实际接地。','',
        '## 目标区停稳率','',
        '| 场景 | 基线 PPO | 稳定下降 PPO | 差值（百分点） |','|---|---:|---:|---:|']
    if p['smoke']:
        lines[2:2]=['仅为短程流程检查，以下小样本不得用于性能结论。','']
    for scene in p['test']['scenarios']:
        a=summary.loc[(scene,'baseline')]; b=summary.loc[(scene,'guided')]
        lines.append(f'| {names[scene]} | {a.physical_pad_success:.1%} | {b.physical_pad_success:.1%} | {(b.physical_pad_success-a.physical_pad_success)*100:+.1f} |')
    ci=result['paired_bootstrap_95_pp']
    lines += ['',f'主风场差值 {result["primary_delta_pp"]:+.1f} 个百分点，配对双向 bootstrap 95% 区间 [{ci[0]:+.1f}, {ci[1]:+.1f}]。仅三个训练种子，该区间只能作初步参考。',
        f'各训练种子的主风场差值（百分点）：{result["per_training_seed_delta_pp"]}。',
        '预先设定的工程门槛：主风场至少提高 5 个百分点，无风下降不超过 3 个百分点，至少 2/3 训练种子改善，主风场超时率增加不超过 3 个百分点。',
        ('本轮达到该工程门槛；统计显著性与工程门槛分别判断，尚未自动替换默认奖励。' if result['engineering_criterion_passed'] else '本轮未达到该工程门槛。保留为候选实验，不替换默认 goal-v1；不把悬停思路表述为已证明有效。'),
        '', '## 首次触地与控制代价','',
        '| 场景 / 方案 | 首次触点在平台内 | 首次触地横速绝对值 | 首次触地竖速绝对值 | 碰撞率 | 超时率 | 平均悬停秒数 | 平均燃料惩罚 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for scene in p['test']['scenarios']:
        for group,label in [('baseline','基线'),('guided','引导')]:
            r=summary.loc[(scene,group)]
            lines.append(f'| {names[scene]} / {label} | {r.first_touch_on_pad:.1%} | {r.first_contact_abs_vx:.3f} | {r.first_contact_abs_vy:.3f} | {r.crashed:.1%} | {r.timeout:.1%} | {r.hover_seconds:.3f} | {r.fuel_penalty:.2f} |')
    lines += ['',
        ('本轮两组在预设近地悬停判据下均未记录到悬停时间，候选尚未形成可观测的“先悬停、再下降”过程。它实现的是软性下降引导，不能称为已验证的悬停适应风方案。'
         if summary.hover_seconds.max()==0 else '表中给出预设近地悬停条件下的停留时间；出现停留不等同于模型已经识别或适应风况。'),
        '首次触点指标使用真实脚/地接触流形：首次接触的所有点均在平台横向边界内才计入；完全未接地的回合按失败计入分母。这不保证后续两脚均落在平台内。',
        '触地速度使用首次脚触地前一物理步的观测值绝对值，只统计发生脚触地的回合，单位是环境归一化单位，不能写成 m/s；接触回合占比见 aggregate.csv。',
        '悬停时间仅统计首次触地之前，同时满足 0.08≤y≤0.6、|x|≤0.2、|vx|≤0.12、|vy|≤0.05 的时间；不是模型内部“适应风”的证明。',
        '燃料惩罚为 0.3×主发动机步数 + 0.03×侧发动机步数。回合最长 1000 步（20 秒仿真时间）。','',
        '## 奖励规则与参数','',
        '以下 x、y、vx、vy、ω 均为环境观测中的归一化量，θ 为角度。参数在实验前固定，没有使用最终测试调参。','',
        '```text',
        'e = max(|x|/0.12, |vx|/0.12, |ω|/0.15)',
        'u = clip(2-e, 0, 1)',
        'h* = min(0.55, 0.18(1-u) + 0.55|x| + 0.35|vx|)',
        'vy* = clip(0.9(h*-y), -0.35, 0.12)',
        'C = 0.4 min(((vy-vy*)/0.35)^2, 4)',
        '  + 0.15 min((max(0,h*-y)/0.2)^2, 4)',
        'A = 60 clip(y/0.3,0,1) min(|θ|,0.4)',
        'r_descent = r_goal + A(next)-A(previous)-C(next)',
        '```','',
        '接地状态的 C 和 A 均设为 0。自然终止步仍直接使用 goal-v1：目标区停稳 +100、其他停稳 0、碰撞/越界 −100，不叠加引导。纯超时没有成功奖励，保留当步密集奖励与引导。',
        'A 的差分部分减轻空中小角度倾斜的惩罚，靠近地面恢复原竖直要求；没有声称保持原任务的最优策略不变。',
        '静止停留时 A 的差分为 0，C 非负，不会单靠延长悬停时间领取引导正奖励；原有燃料成本继续存在。','',
        '## 视频与复现','',
        '[视频入口](demos/index.html) · [主风场](demos/wind/comparison.mp4) · [强组合风](demos/combined_20_2/comparison.mp4) · [无风](demos/nominal/comparison.mp4)',
        '演示使用预先固定的训练种子 42 和场景种子 81000，不按成功与否选片。左右同时开始，较早结束的一侧停留在最后一帧；无时间拉伸。视频显示原始环境回报，不能直接当作训练奖励。','',
        '[改善与退步案例](demos/examples/index.html) 在测试后按结果选片：固定训练种子 42，分别取主风场改善/退步类别中的最小场景编号。它们用于解释个案，不作为整体性能证据。','',
        '```bash',
        'python -m lunarlander.study_descent train --study artifacts/descent_recheck --workers 6',
        'python -m lunarlander.study_descent evaluate --study artifacts/descent_recheck --workers 6',
        'python -m scripts.make_descent_demos --study artifacts/descent_recheck',
        'python -m scripts.make_descent_cases --study artifacts/descent_recheck',
        'python -m scripts.report_descent --study artifacts/descent_recheck',
        '```','',
        '参考：[Gymnasium 官方 Heuristic](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/lunar_lander.py) 的偏移相关目标高度。本文的速度/旋转门槛、连续高度参考与奖励系数是本项目候选设计，不是原论文或官方示例已验证的最优参数。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': main()
