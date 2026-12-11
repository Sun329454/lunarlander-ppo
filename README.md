# LunarLander PPO：抗风与目标区着陆

强化学习课程项目 7。当前默认方案为 **在线扰动补偿＋稳定接地后停止点火**。最终评估使用高摩擦 `friction-v1`，成功要求目标区内双腿真实接地并自然停稳；保持四动作。历次版本见 [CHANGELOG](CHANGELOG.md)。

## 1. 在线扰动补偿

原版已经有在线补偿，本次回应“能否自行实现优化”的建议，在原框架上自行实现较简单的估计与补偿模块：

- 用动作后的运动残差＋EMA 平滑估计扰动，替代直接调用官方 `Phi_Net` 和域分类网络。
- 将扰动估计与位置、姿态纠偏反馈分开，便于解释和调整。
- 增加 3 步观测积累后启用补偿，并在接近地面时逐渐减弱倾角修正。

限幅、首次触地后关闭补偿等机制沿用原版。当前使用横向力补偿，PPO 继续根据真实角度和角速度控制姿态；在线不读取风力真值，离线校准可使用模拟器标签。这是自实现的替代补偿方法，并非完整重写 Neural-Fly 网络。

五个独立种子从随机网络开始，分别重建完整训练链及各自的补偿器，每种子 4,718,592 步。以下为 15 风况、每模型每风况 100 回合的补偿单项对照，两组均关闭收尾规则：

| 方案 | 15 风况平均成功率 | 无风 | 强组合风 20/2 |
|---|---:|---:|---:|
| 无补偿 | 80.61% | 98.80% | 46.00% |
| 在线扰动补偿 | 85.29% | 99.40% | 51.80% |

平均提升 **4.68 个百分点**，95% 配对区间 [+2.97,+6.63]，五个种子均改善。这证明的是本轮相对无补偿的收益，不能据此宣称优于原版网络方案。新种子表现仍有 74.40%–92.40% 的差异；双通道消融结果保留在完整证据中。

[完整训练与结果](artifacts/full_pipeline_v1/report.md) · [逐风况数据](artifacts/full_pipeline_v1/grid.csv) · [固定种子对照视频](artifacts/full_pipeline_v1/demos/index.html)

## 2. 稳定接地后停止点火（已启用）

双脚真实接地、中心在平台安全范围内，且速度、倾斜和旋转连续满足阈值 5 帧（0.1 秒）后，关闭发动机，让物理引擎自然判定停稳；状态失稳或接触丢失时交还 PPO 控制。

在另一套独立测试种子上，成功率 **81.41%→82.37%（+0.96 个百分点）**，超时率 2.92%→1.96%；救回 74 个原超时回合，新增 2 个失败。多重比较校正后的约 98.33% 区间为 [+0.11,+2.15]。

**12/12 起默认启用**，沿用已测试参数，不改变 PPO 权重、奖励或成功判据。观察到的小幅收益略低于原定 +1 个百分点门槛；本项目此次明确选择采用，原实验报告中的门槛判定和原始数据保留。两项结果来自不同测试种子，应分别与各自对照比较。

[完整复核与限制](artifacts/full_pipeline_recheck_v1/report.md) · [救回与退步视频（按结果选例）](artifacts/full_pipeline_recheck_v1/cases/index.html)

## 运行当前方案

[当前配置](configs/current_controller.json) 默认启用两项功能，并沿用五个完整训练模型。以下命令默认运行模型 201；`--model 202` 等参数可切换独立训练种子。

```bash
python -m lunarlander --output artifacts/current_demo --video
# 同一初始条件关闭接地停火，作配对对照
python -m lunarlander --output artifacts/current_control --video --no-settle
```

可用 `--wind 15 --turbulence 1 --seed 730000` 指定风况和环境种子；输出目录必须是新目录。历史实验入口保留原分组设置，不随当前默认配置变化。

[当前入口的验证与视频](artifacts/current_controller_v2/index.html)

## 复现

Python 3.11–3.13，在项目根目录执行。新输出目录须不存在，完成阶段可按原命令续跑。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q

# 完整训练、独立校准及补偿对照
python -m lunarlander.study_full_pipeline init --output artifacts/full_repeat
python -m lunarlander.study_full_pipeline train --output artifacts/full_repeat --workers 5
python -m lunarlander.study_full_pipeline calibrate --output artifacts/full_repeat --workers 5
python -m lunarlander.study_full_pipeline evaluate --output artifacts/full_repeat --workers 4

# 收尾规则验证、配对测试及分析
python -m lunarlander.study_full_recheck init --output artifacts/finish_repeat --study artifacts/full_repeat
python -m lunarlander.study_full_recheck validation --output artifacts/finish_repeat --workers 4
python -m lunarlander.study_full_recheck test --output artifacts/finish_repeat --workers 4
python -m scripts.report_full_pipeline --study artifacts/full_repeat --recheck artifacts/finish_repeat
python -m scripts.audit_full_pipeline --study artifacts/full_repeat
python -m scripts.make_full_pipeline_demos --study artifacts/full_repeat --recheck artifacts/finish_repeat
python -m scripts.make_full_pipeline_cases --recheck artifacts/finish_repeat
```

收尾复核保留预判、组合等对照数据以便审查；它们没有作为本次功能采用。`artifacts/` 保存模型、训练记录、逐回合数据与视频，仓库不包含课程报告和 PPT。完整训练链继承了历史预训练与引导阶段，重建该链不等于证明每一阶段独立有效。
