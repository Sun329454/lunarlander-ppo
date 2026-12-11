# LunarLander PPO：抗风与目标区着陆

强化学习课程项目 7。默认采用高摩擦环境与目标对齐奖励；稳定下降引导保留为候选实验。历次版本见 [CHANGELOG](CHANGELOG.md)。

## 当前默认方案

- `friction-v1`：修复接触状态，地面与起落架摩擦均为 2.0；使用有限摩擦，保留旋转、翻倒和再次离地，不锁定脚部。
- `goal-v1`：最终目标区停稳 +100，其他停稳 0，碰撞/越界 −100。成功要求自然停稳、中心在平台内、双腿实际接地；不等同于首次触地精准。
- 风训练使用 `focused-v1`：25% 无风、50% 全范围随机风、25% 中强联合风。风力与力矩随时间变化，接地期间停风，腾空后恢复。

## 新实验：稳定后下降引导

`descent-v1` 根据横向偏移、漂移和旋转调整目标高度与下降速度，并部分放松空中的竖直姿态要求；PPO 自己选择动作，没有额外控制器接管。

三组配对训练，每个模型在高摩擦环境新增 524,288 步；四个场景共测试 2,400 回合。下表为最终目标区停稳率，每格 300 回合。

| 场景 | 基线 PPO | 稳定下降 PPO |
|---|---:|---:|
| 无风 | 100.0% | 100.0% |
| 主风场 15/1.5 | 68.7% | 71.0% |
| 纯风 20 | 60.7% | 60.0% |
| 强组合风 20/2 | 34.7% | 38.0% |

主风场提高 2.3 个百分点，配对 bootstrap 95% 区间为 −4.0 至 +8.7 个百分点，未达到预设工程门槛。按预设近地悬停判据，两组均未记录到悬停；触地速度也未全面改善。因此保留为候选，不替换默认 `goal-v1`。

[完整实验](artifacts/descent_v1/report.md) · [逐回合数据](artifacts/descent_v1/evaluation/episodes.csv) · [固定种子对照视频](artifacts/descent_v1/demos/index.html) · [改善与退步案例](artifacts/descent_v1/demos/examples/index.html)

固定视频未按结果筛选；案例视频在测试后各选一例改善与退步，并明确标注，不能代替整体统计。

## 强风失败诊断与近地姿态候选

对既有回合按真实首次触点和最终结局交叉统计，并保留逐步轨迹及两个配对案例。另完成三训练种子的近地姿态奖励对照。强组合风目标区停稳率为 46.0% → 44.0%，未达到预设采用门槛，默认仍为 goal-v1。[诊断、对照与复现](artifacts/attitude_v1/report.md)

## 近地横向偏差候选

根据强组合风回放，测试近地腾空时的额外横向偏差成本。三种子配对实验中，主风场最终停稳率为 70.3% → 74.0%，强组合风为 41.0% → 39.0%。候选未达到预设采用门槛，默认保留 goal-v1。[实验结果与复现](artifacts/lateral_v1/report.md)

## 近地向外速度候选

对接近平台边界、且正向外漂的低空状态增加奖励成本。强组合风下，首次触点入台率为 48.7% → 54.7%，最终目标区停稳率两组均为 39.3%。候选未达到预设采用门槛。[实验结果与复现](artifacts/outward_v1/report.md)

## 运行

Python 3.11–3.13，依赖见 `requirements.txt`。在项目根目录执行，输出目录必须未使用：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# 复现三种子、两组配对实验
python -m lunarlander.study_descent train --study artifacts/descent_recheck --workers 6
python -m lunarlander.study_descent evaluate --study artifacts/descent_recheck --workers 6
python -m scripts.make_descent_demos --study artifacts/descent_recheck
python -m scripts.make_descent_cases --study artifacts/descent_recheck
python -m scripts.report_descent --study artifacts/descent_recheck
```

单独训练仍用 `python -m lunarlander.train`；显式传入 `--reward-version descent-v1` 才启用新引导，风随机化需同时指定 `--domain randomized --wind-distribution focused-v1`。

## 历史版本

[高摩擦物理检查与视频](artifacts/friction_v1/report.md) · [奖励优化](artifacts/reward_study_v1/analysis_v2/report.md) · [风分布优化](artifacts/wind_focus_v1/analysis/report.md)。旧环境成绩不能与本轮直接比较，历史协议与数据保留。

`lunarlander/` 算法与环境；`scripts/` 复现与演示；`tests/` 自动检查；`artifacts/` 权重、实验证据与视频。课程报告与 PPT 不放在仓库中。
