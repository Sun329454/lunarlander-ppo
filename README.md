# LunarLander PPO：抗风与目标区着陆

强化学习课程项目 7。本次更新聚焦两项：**在线扰动补偿**、**稳定接地后停止点火**。最终评估使用高摩擦 `friction-v1`，成功要求目标区内双腿真实接地并自然停稳；保持四动作。历次版本见 [CHANGELOG](CHANGELOG.md)。

## 1. 在线扰动补偿

根据执行动作后实际运动与预期运动的偏差估计扰动，经 EMA 平滑、限幅后修正 PPO 输入；当前使用横向力补偿，PPO 继续根据真实角度和角速度控制姿态。首次触地后关闭补偿，在线不读取风力真值；离线校准可使用模拟器标签。

五个独立种子从随机网络开始，分别重建完整训练链及各自的补偿器，每种子 4,718,592 步。以下为 15 风况、每模型每风况 100 回合的配对测试：

| 方案 | 15 风况平均成功率 | 无风 | 强组合风 20/2 |
|---|---:|---:|---:|
| 无补偿 | 80.61% | 98.80% | 46.00% |
| 在线扰动补偿 | 85.29% | 99.40% | 51.80% |

平均提升 **4.68 个百分点**，95% 配对区间 [+2.97,+6.63]，五个种子均改善。新种子表现仍有 74.40%–92.40% 的差异。双通道消融保留在完整证据中，本轮未证明仅横向力稳定优于双通道，不将关闭转矩单列为新功能。

[完整训练与结果](artifacts/full_pipeline_v1/report.md) · [逐风况数据](artifacts/full_pipeline_v1/grid.csv) · [固定种子对照视频](artifacts/full_pipeline_v1/demos/index.html)

## 2. 稳定接地后停止点火（可选）

双脚真实接地、中心在平台安全范围内，且速度、倾斜和旋转连续满足阈值 5 帧（0.1 秒）后，关闭发动机，让物理引擎自然判定停稳；状态失稳或接触丢失时交还 PPO 控制。

在另一套独立测试种子上，成功率 **81.41%→82.37%（+0.96 个百分点）**，超时率 2.92%→1.96%；救回 74 个原超时回合，新增 2 个失败。多重比较校正后的约 98.33% 区间为 [+0.11,+2.15]。

这是小幅收尾收益，略低于预设 +1 个百分点采用门槛，作为可选实验保留，**未默认启用**。它不改变 PPO 权重、奖励或成功判据。两项结果来自不同测试种子，应分别与各自对照比较。

[完整复核与限制](artifacts/full_pipeline_recheck_v1/report.md) · [救回与退步视频（按结果选例）](artifacts/full_pipeline_recheck_v1/cases/index.html)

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
