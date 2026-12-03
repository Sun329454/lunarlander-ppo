# LunarLander PPO：抗风与目标区着陆

强化学习课程项目 7。使用 PPO 完成离散动作月球着陆，研究随机风训练、接触判据与奖励目标的一致性。

## 当前版本

- 环境：`contact-v1`，已修复多接触情况下触地标志被提前清除的问题。
- 奖励基线：默认 `goal-v1`；目标区停稳 +100，其他停稳 0，碰撞/越界 -100，其他奖励保持不变。`original` 仅作历史对照。
- 成功：自然停稳、无碰撞/越界、机身中心在平台内、两腿实际接触地面；不等同于首次触地足够平缓。
- 当前研究只包含标准环境和风/湍流；完整改动见 [CHANGELOG](CHANGELOG.md)。

两组各 3 个训练种子、每组每场景 300 个测试回合；完整测试含规则策略及 11 个场景，共 7,700 回合。

| 目标区着陆率 | 原奖励 | `goal-v1` |
|---|---:|---:|
| 标准环境 | 97.7% | 100.0% |
| 组合风 15/1.5（主指标） | 54.3% | 57.0% |
| 纯强风 20 | 39.3% | 47.7% |
| 强组合风 20/2 | 30.0% | 33.0% |

主指标提高 **2.7 个百分点**，95% 配对 bootstrap 区间为 **[-7.0, +13.3]**，尚不能断言稳定提升。`goal-v1` 作为后续基线的依据是终止成功奖励与任务定义一致；预设 +5 个百分点标准用于评价性能改善，不决定定义是否正确。两组训练条件相同，仅终止奖励不同。

当前已对齐终止判据；密集奖励和发动机成本仍参与累计回报，不代表已证明累计回报与成功率完全等价。后续在 `goal-v1` 上逐项验证这些权重和训练方法。

## 运行

Python 3.11–3.13，依赖版本见 `requirements.txt`。在项目根目录执行：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# 单次目标奖励训练；输出名称必须未使用
python -m lunarlander.train --name goal_seed42 --seed 42 --domain randomized --reward-version goal-v1

# 完整三种子配对实验；最终测试在模型选择结束后单独执行
python -m lunarlander.study_reward train --output artifacts/reward_reproduction --workers 3
python -m lunarlander.study_reward evaluate --study artifacts/reward_reproduction --workers 6
python -m lunarlander.study_reward analyze --study artifacts/reward_reproduction
```

训练按物理目标区成功率选择模型，并设置标准场景验证门槛；验证和最终测试种子分离。每次运行使用新目录。`--smoke` 仅做短程流程检查，不代表正式效果。

## 结果与视频

- 本轮：[实验协议](artifacts/reward_study_v1/protocol.json) · [对照结果与基线说明](artifacts/reward_study_v1/analysis_v2/report.md) · [逐回合数据](artifacts/reward_study_v1/evaluation/episodes.csv)。
- 本轮视频：[标准环境](artifacts/reward_study_v1/demos/nominal/comparison.mp4) · [有风环境](artifacts/reward_study_v1/demos/wind/comparison.mp4)。固定训练种子 42、演示种子 80000，未按成败筛选；下载后可用 [视频入口](artifacts/reward_study_v1/demos/index.html) 播放。
- 接触修复：[验证记录](artifacts/contact_fix_v1/report.md)。
- 分层风训练：[结果](artifacts/p1b_analysis_v1/report.md)；未达到预设优化目标，保留均匀随机风方案。
- 历史随机风视频：[改善案例](artifacts/wind_study_v1/demos/wind_improvement/comparison.mp4) · [失败案例](artifacts/wind_study_v1/demos/wind_remaining_failure/comparison.mp4)。视频为演示案例，不能代替成功率统计。

查看当前环境中的模型行为：

```bash
python -m lunarlander.demo --model artifacts/reward_study_v1/runs/goal_seed42/best_model.zip --scenario wind --seed 80000
```

## 文件

`lunarlander/` 算法、环境和分析；`scripts/` 历史复现工具；`tests/` 自动检查；`artifacts/` 版本化权重、结果和视频。课程报告与 PPT 不放在仓库中。

历史结果与源码快照保持不可变，旧环境结果不与新环境成功率直接相减。需要复核旧实验时，按 [版本记录](CHANGELOG.md) 使用对应环境、标签与快照。

算法、环境与外部项目的借鉴范围见 [参考资料](CHANGELOG.md#参考与借鉴范围)。
