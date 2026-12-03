# LunarLander PPO：抗风与目标区着陆

强化学习课程项目 7。当前为本地开发版本 `friction-v1`，尚未上传 GitHub。

## 当前环境与目标

- 新训练、无协议评估和视频入口默认使用 `friction-v1`：在接触修复的基础上，提高地面与起落架的摩擦。
- 地表与起落架的摩擦系数均为 **2.0**；旧地表为 0.1、旧起落架为 0.2。新参数在每次重置的第一次物理步之前生效。
- 使用有限摩擦，保留腿部关节、发动机、碰撞失败和腾空运动。脚底不滑时，机身仍可能转动或倾倒；不会把腿焊在地面上。
- 奖励仍为 `goal-v1`：目标区停稳 +100，其他停稳 0，碰撞/越界 −100，密集奖励与控制成本保持原样。
- 成功仍指最终自然停稳、无碰撞/越界、中心在平台内且双腿实际接地，不等同于首次触地精准。
- 风训练可使用 `focused-v1`：25% 无风、50% 全范围随机风、25% 中强联合风。接地期间仍停止施加风与湍流，再次腾空后恢复。

## 物理改动检查

用同一批 3 个旧模型、相同地形和风种子配对检查，三个场景共 360 回合。以下是每回合接触滑移估计的均值，模型未针对高摩擦重新训练。

| 场景 | 旧摩擦 | 高摩擦 |
|---|---:|---:|
| 标准环境 | 0.091 m | 0.009 m |
| 主风场 15/1.5 | 0.793 m | 0.073 m |
| 强组合风 20/2 | 0.918 m | 0.093 m |

滑移估计由实际接触点切向速度逐步积分得到；机身横移另行统计。强组合风中的再次离地次数有所增加；新环境的正式模型仍需重新训练，不能沿用旧环境的成功率结论。

## 运行

Python 3.11–3.13，依赖见 `requirements.txt`；在项目根目录执行：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# 在高摩擦环境中继续训练；名称必须未使用
python -m lunarlander.train --name friction_seed42 --seed 42 --domain randomized --wind-distribution focused-v1 --environment-version friction-v1 --reward-version goal-v1 --init-model artifacts/wind_focus_v1/runs/focused_seed42/best_model.zip

# 训练完成后，在同一个高摩擦环境评估
python -m lunarlander.evaluate --policies friction_seed42 --environment-version friction-v1 --output artifacts/friction_test --episodes 100 --seed-start 83000

# 复现物理检查及视频；使用新目录
python -m scripts.check_friction --output artifacts/friction_recheck
python -m scripts.make_friction_demos --study artifacts/friction_recheck
```

旧环境仍可显式指定 `contact-v1` 或 `legacy-v3`。历史实验协议固定原环境；历史实验脚本与底层兼容接口不自动改写为新环境。短程训练检查仅验证流程，不代表正式训练成绩。

## 结果与视频

- 高摩擦：[完整检查](artifacts/friction_v1/report.md) · [逐回合数据](artifacts/friction_v1/episodes.csv) · [协议](artifacts/friction_v1/protocol.json)。
- 新视频：[标准环境](artifacts/friction_v1/demos/nominal/comparison.mp4) · [主风场](artifacts/friction_v1/demos/wind/comparison.mp4) · [强组合风](artifacts/friction_v1/demos/combined_20_2/comparison.mp4) · [视频入口](artifacts/friction_v1/demos/index.html)。左右为同一旧模型在原摩擦/高摩擦下的过程，固定种子 81000，未按成败筛选；视频分数为原始环境回报，训练仍使用 `goal-v1`。
- 先前的低摩擦实验：[奖励优化](artifacts/reward_study_v1/analysis_v2/report.md) · [风优化](artifacts/wind_focus_v1/analysis/report.md)。
- 版本记录和参考资料见 [CHANGELOG](CHANGELOG.md)。

`lunarlander/` 算法、环境和分析；`scripts/` 复现与演示；`tests/` 自动检查；`artifacts/` 权重、结果和视频。课程报告与 PPT 不放在仓库中。
