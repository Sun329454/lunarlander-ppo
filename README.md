# LunarLander PPO：抗风与目标区着陆

强化学习课程项目 7。训练基线为 `goal-v1 + friction-v1 + focused-v1`；本版采用自行实现的 **仅横向力在线补偿（axis-adaptive-v1）**，作为冻结 PPO 的可选推理模块。历次版本见 [CHANGELOG](CHANGELOG.md)。

## 当前方案

- **目标对齐**：目标区自然停稳 +100，其他停稳 0，碰撞或越界 −100。成功要求机身中心在平台内、双腿真实接地；超时不算成功。
- **物理与训练**：地面和腿部摩擦系数均为 2.0；训练按 25% 无风、50% 全范围随机风、25% 中强联合风采样，保持四个离散动作。
- **在线补偿**：由动作与实际运动的偏差估计扰动，经 EMA 平滑、限幅后修正 PPO 输入，首次触地后关闭。不调用官方 Neural-Fly 网络，不读取实时风力真值。只关闭额外转矩补偿，PPO 仍使用真实角度、角速度控制姿态。

## 验证结果

先用 5,400 回合验证选参，再做 24,000 回合独立测试；每个模型在 15 种风况各测 100 回合，同模型、同环境种子配对。

| 模型组 | 原双通道补偿 | 仅横向力补偿 | 差值及 95% 配对区间 |
|---|---:|---:|---|
| 原有 3 个模型 | 85.62% | 87.00% | +1.38 个百分点，[+0.33,+2.49] |
| 从头训练 5 个模型 | 69.20% | 74.81% | +5.61 个百分点，[+2.51,+8.43] |

两批均通过预设门槛，8 个训练种子的平均表现均改善。最强组合风 20/2 下，原模型 −1.33、新模型 +5.20 个百分点，收益不覆盖所有风况。两批训练历史不同，不能横向比较绝对成绩；5 个新模型各训练 2,097,152 步，其中两个无风验证仅 80%，未剔除较弱种子。

[完整结果与复现数据](artifacts/axis_adaptive_v1/report.md) · [固定种子对照视频](artifacts/axis_adaptive_v1/demo/comparison.mp4) · [最初补偿对照](artifacts/adaptive_v1/report.md) · [触地诊断](artifacts/touchdown_diagnostic_v1/report.md)

延长悬停、六动作、触地前预判未获稳定收益；接地后停止点火仅有局部收益，未达到预设采用门槛，均未并入本次发布。结论保留在改动记录，完整实验留在本地。

## 运行

Python 3.11–3.13，在项目根目录执行：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q

# 从头训练；省略这些参数时，训练入口默认使用无风环境
python -m lunarlander.train --domain randomized --wind-distribution focused-v1 --reward-version goal-v1

# 用已有权重重录对照视频；输出目录须不存在
python -m scripts.make_axis_demo --study artifacts/axis_adaptive_v1 --output artifacts/demo_recheck

# 重新验证选参，再独立测试两批模型；不需要重新训练 PPO
python -m lunarlander.study_axis_adaptive validate --output artifacts/axis_recheck --workers 4
python -m lunarlander.study_axis_adaptive test --output artifacts/axis_recheck --workers 4
python -m lunarlander.study_axis_adaptive fresh --output artifacts/axis_recheck --workers 4
python -m scripts.report_axis_adaptive --study artifacts/axis_recheck
```

补偿只改变推理输入，不改变奖励或 PPO 权重。新模型使用 8 维观测，旧模型使用 15 维观测并保留原前段/窗口策略。`artifacts/` 提供权重、逐回合数据、协议和视频；源码与测试分别在 `lunarlander/`、`scripts/`、`tests/`。仓库不包含课程报告和 PPT。
