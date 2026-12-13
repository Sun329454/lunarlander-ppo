# D0 第⑤阶段短悬停奖励消融

从统一版 73448c1 五个种子各自的 descent 最佳点及其零扩展权重出发，同一平台重新训练两路。第⑤阶段让两组看到相同的窗口状态和计数，唯一干预是触发窗口时是否用缓降参考替换竖速成本。每路每种子依次训练 ⑤、⑥、⑦、⑧，每阶段 262,144 步。两组均沿用第⑥阶段原有 uniform 训练（其中仍含悬停奖励）及第⑦阶段混合窗口训练。此消融检验提前在第⑤阶段专门训练短悬停的增量。最终评估均为正常下降 D0，关闭在线补偿和接地停火。

15 风况等权，环境种子 928000–928099，5 个模型，共 15,000 回合。逐一核实两组的模型编号、风况、环境种子和初始状态指纹。训练审计核对 40 个阶段的模型来源、哈希和共 10,485,760 个新增训练步。

| 场景 | 正常下降训练 | 短悬停训练 | 差值及配对 95% 区间（百分点） |
|---|---:|---:|---:|
| 全风况（主指标） | 76.96% | 78.87% | +1.91 [−1.83,+5.51] |
| 无风 | 99.20% | 99.40% | +0.20 [−0.80,+1.20] |
| 纯强横风 20/0 | 56.80% | 59.80% | +3.00 [−7.20,+14.40] |
| 强组合风 20/2 | 38.00% | 40.40% | +2.40 [−4.20,+8.80] |

每路 7,500 回合，短悬停组停稳 5,915 次，正常下降组 5,772 次。五模型差值依次为 +4.60、+1.20、+5.80、+0.67、−2.73 个百分点。超时率 3.04% → 1.88%，平均燃料成本 50.29 → 52.35。区间按模型和共享环境种子分别有放回抽样，保留方案配对、风况等权，重复 20,000 次。分场景区间仅作探索。平均收益为正，但种子间有差异，主指标区间跨零。实验不检验取消所有后续悬停训练或在飞行时主动探风。两路重新训练并使用新测试集，绝对成功率不能与历史 D0 拼接归因。

沿用统一版 NumPy 策略推理时出现矩阵乘法告警。额外独立强风种子下两组各五个模型共 3,696 次决策检查，逐层输出均有限，所有动作与 PyTorch 一致；此为抽查。

[首次触地诊断](touchdown_report.md) · [协议](protocol.json) · [训练审计](training_audit.csv) · [逐回合结果](episodes.csv) · [逐模型](ablation_models.csv) · [逐风况](ablation_grid.csv) · [推理核对](inference_audit.json)

## 复核与重训

安装仓库根目录 requirements.txt 后，在根目录执行以下命令。首触分析读取统一版 test.csv，消融统计读取本目录已发布的 episodes.csv，训练审计检查各阶段权重及起点。归档配置中本机路径已改为仓库相对路径。

```bash
python artifacts/d0_hover_ablation_v1/analyze_touchdown.py
python artifacts/d0_hover_ablation_v1/report_ablation.py
python artifacts/d0_hover_ablation_v1/verify_training.py
python artifacts/d0_hover_ablation_v1/check_inference.py
```

完整重训请复制脚本到新的同级目录，避免复用已完成的训练和评估。训练程序依赖仓库内 full_pipeline_v1 的五组初始权重。平台及数值库差异可能影响重新训练结果。

```bash
mkdir artifacts/d0_hover_rerun
cp artifacts/d0_hover_ablation_v1/*.py artifacts/d0_hover_rerun/
python artifacts/d0_hover_rerun/experiment.py
python artifacts/d0_hover_rerun/verify_training.py
python artifacts/d0_hover_rerun/report_ablation.py
```
