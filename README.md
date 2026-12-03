# LunarLander PPO：抗风与目标区着陆

强化学习课程项目 7。使用 PPO 完成离散动作月球着陆，研究风场随机化训练与奖励目标对齐。

## 当前方案（v2.0.0）

- 环境 `contact-v1`：修复多接触情况下触地标志被提前清除的问题。
- 奖励 `goal-v1`：目标区停稳 +100，其他停稳 0，碰撞/越界 -100；其他密集奖励和发动机成本不变。
- 成功：自然停稳、无碰撞/越界、机身中心在平台内、两腿实际接触地面；不等同于首次触地足够平缓。
- 推荐风训练配置 `focused-v1`：25% 无风、50% 全范围随机风、25% 中强联合风。每回合采样强度，保留环境的风力变化公式。

全范围风力 W∈[0,20]、湍流 T∈[0,2]；中强范围 W∈[10,20]、T∈[1,2]。仅在双腿均离地时施加风与湍流，接地期间停止，再次腾空后恢复。

## 本轮结果

两组从相同的 `goal-v1` 检查点继续训练，每个种子均新增 1,048,576 步；仅风场采样比例不同，奖励、学习率及选模型规则相同。各 3 个训练种子、每组每场景 300 个测试回合；含规则策略及 11 个场景，共 7,700 回合。

| 目标区着陆率 | 均匀随机风继续训练 | 中强风加权继续训练 |
|---|---:|---:|
| 标准环境 | 100.0% | 99.7% |
| 组合风 15/1.5（主指标） | 62.0% | 67.0% |
| 纯强风 20 | 49.7% | 53.3% |
| 强组合风 20/2 | 24.3% | 32.7% |

主指标 **+5.0 个百分点**，2/3 训练种子改善，达到预设工程标准；95% 配对 bootstrap 区间为 **[-6.0, +16.0]**，尚不能宣称稳定优于均匀随机风。纯湍流 2 的成功率为 79.0%→75.3%，仍有取舍。强风区域（W≥15、T≥1.5）实际占训练步数的比例为 4.1%→7.8%。

本轮对比包含两组相同的追加训练，不把相对旧实验 57% 的变化全部归因于风采样。`goal-v1` 仍是任务对齐奖励基线，整体累计回报与成功率的等价性尚未证明。

## 运行

Python 3.11–3.13，依赖版本见 `requirements.txt`。在项目根目录执行：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# 单次中强风继续训练；名称必须未使用
python -m lunarlander.train --name wind_focus_seed42 --seed 42 --domain randomized --wind-distribution focused-v1 --reward-version goal-v1 --init-model artifacts/reward_study_v1/runs/goal_seed42/best_model.zip

# 复现完整配对实验，包括固定验证集、训练预算和独立测试
python -m lunarlander.study_wind_focus train --output artifacts/wind_focus_reproduction --workers 3
python -m lunarlander.study_wind_focus evaluate --study artifacts/wind_focus_reproduction --workers 6
python -m lunarlander.study_wind_focus analyze --study artifacts/wind_focus_reproduction
python -m scripts.make_wind_focus_demos --study artifacts/wind_focus_reproduction
```

模型按验证集的物理目标区成功率选择，最终测试前锁定；每次运行使用新目录。`--smoke` 仅检查流程。为兼容历史复现，未指定 `--wind-distribution` 时仍使用 `uniform`；推荐配置需显式传入 `focused-v1`。

## 结果与视频

- 本轮：[实验协议](artifacts/wind_focus_v1/protocol.json) · [完整分析](artifacts/wind_focus_v1/analysis/report.md) · [结果图](artifacts/wind_focus_v1/analysis/wind_comparison.png) · [逐回合数据](artifacts/wind_focus_v1/evaluation/episodes.csv)。
- 对照视频：[标准环境](artifacts/wind_focus_v1/demos/nominal/comparison.mp4) · [主风场](artifacts/wind_focus_v1/demos/wind/comparison.mp4) · [强组合风](artifacts/wind_focus_v1/demos/combined_20_2/comparison.mp4)；下载后可用 [视频入口](artifacts/wind_focus_v1/demos/index.html) 播放。固定训练种子 42、演示种子 81000，未按成败筛选。
- 奖励优化：[结果与基线说明](artifacts/reward_study_v1/analysis_v2/report.md)；接触修复：[验证记录](artifacts/contact_fix_v1/report.md)。
- v1/v2 等历史改动、旧实验和参考资料均保留在 [CHANGELOG](CHANGELOG.md)。

## 文件

`lunarlander/` 算法、环境和分析；`scripts/` 复现与演示；`tests/` 自动检查；`artifacts/` 版本化权重、结果和视频。课程报告与 PPT 不放在仓库中。

历史权重和本轮实验结果保持原样；历史材料已按当前研究范围整理，保留副本以当前校验清单为准，原执行源码指纹另列于来源记录。旧环境结果不与修复后环境直接相减。
