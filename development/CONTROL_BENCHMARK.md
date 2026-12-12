# 补偿与接地控制统一比较（2026-12-12）

只比较本次控制方案，使用 `full_pipeline_v1` 的已有五个完整训练模型 201–205。不重新训练 PPO，不改变已有校准器，不混入旧测试集的百分比。

11 个方案：无补偿；同学原版常数基、Neural-Fly prediction、Neural-Fly composite；自行实现双通道、仅横向力；仅横向力加预判、加停火、加两者；无补偿加停火；原版 composite 加停火。

- 固定同一组最终环境种子 840000–840099。
- 固定 15 风况：横风 `[0,5,10,15,20]` × 转矩扰动 `[0,1,2]`。
- 每方案 5 × 15 × 100 = 7,500 回合，合计 82,500 回合。
- 统一高摩擦环境和自然平台停稳判据；超时不算成功。
- 原版网络按原实现，将同一批五个模型的轨迹合并拟合一套共享表征，不直接沿用旧三模型的网络权重。固定上游实现、原有训练目标、18 个 epoch 和网络初始化种子 907；拟合环境种子 821000 起，增益验证种子 826000 起，与最终测试分离。
- 四项主要比较预先锁定，给出 98.75% 多重比较校正区间；其他对照给出探索性 95% 区间。
- 每个方案使用同一个基础 PPO 和残差校准器；结果审计还会核对与此前两组报告的全部模型哈希一致。

完整结果位于 `artifacts/control_benchmark_v3/`；`comparison.html` 为可排序总表，`report.md` 为完整口径说明，CSV 保留逐回合和每种子数据。v1 仅采集轨迹；v2 在原版单精度正规方程求解时失败，均未执行正式验证或测试。v3 使用双精度增广 QR 求解相同的 ridge=0.02 目标；网络、初始化种子、epoch 和超参数不改。

复现（请选择新的输出目录）：

```powershell
python -m lunarlander.study_control_benchmark init --output artifacts/new_control_benchmark
python -m lunarlander.study_control_benchmark fit --output artifacts/new_control_benchmark --workers 5
python -m lunarlander.study_control_benchmark validation --output artifacts/new_control_benchmark --workers 5
python -m lunarlander.study_control_benchmark test --output artifacts/new_control_benchmark --workers 6
python -m scripts.report_control_benchmark --output artifacts/new_control_benchmark
python -m scripts.plot_control_benchmark --output artifacts/new_control_benchmark
```

官方 `mlmodel.py` 固定到 `aerorobotics/neural-fly@0ed50246b1f1db194e8f0726749351636d3501bf`；SHA256 为 `cc927bfcb2568b441e1d64860b6b20591e5854788e8126d42f512eb58931146a`，本地路径为 `third_party/neural_fly_0ed5024/mlmodel.py`。

短流程检查使用单独的 899xxx 种子，不作为性能证据。当前已启用的仅横向力＋接地停火应用配置不随本次测试排名自动改变。
