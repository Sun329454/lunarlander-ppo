# LunarLander PPO：抗风与目标区着陆

强化学习课程项目 7。当前方案：**完整 PPO 策略＋自行实现的在线扰动补偿（仅横向力）＋稳定接地后停止点火**。使用高摩擦环境 `friction-v1`；成功指自然停稳、中心在平台内且双脚真实接地，超时算失败。

## 五种子从零重训（2026年12月14日）

统一使用201–205五个种子，从随机初始化重建训练链，完成130次实际训练、74,711,040步。共享前段，训练改动配同父模型、同追加预算的直接对照。逐版本正式评测427,500回合，在线控制正式评测82,500回合，完整记录与模型已归档。

| 方案 | 15风况平均目标区停稳率 |
|---|---:|
| 新D0 | 81.84% |
| EMA双通道 | 85.05% |
| 仅横向力 | 86.93% |
| 横向力＋稳定接地停火 | 87.48% |

最终组合相对D0为+5.64个百分点，探索性95%配对区间[+2.69,+9.16]。训练节点统一固定最终检查点，新旧批次分别报告。

[完整报告与归档说明](artifacts/unified_five_seed_v1/README.md) · [前段全部版本](artifacts/unified_five_seed_v1/front_versions_report.md) · [同预算比较](artifacts/unified_five_seed_v1/paired_comparisons.csv) · [在线控制比较](artifacts/unified_five_seed_v1/controls/comparisons.csv)

## 此前统一控制评测：同一套模型、同一套测试种子

使用已有完整训练模型 **201–205**，本轮不重训 PPO。11 个方案共用环境种子 **840000–840099**、15 个风况；每方案 7,500 回合，共 **82,500 回合**。平均值为 15 风况等权平均。

| 方案 | 平均成功率 | 无风 | 横风 20/0 | 强组合风 20/2 |
|---|---:|---:|---:|---:|
| 基础策略 D0：关闭补偿与停火 | 80.87% | 99.20% | 65.60% | 41.20% |
| 同学原版 Neural-Fly 复合更新 | 81.47% | 99.80% | 65.20% | 40.60% |
| 自行实现补偿：仅横向力 | 85.32% | 100.00% | 77.40% | 45.40% |
| **当前：仅横向力＋接地停火** | **86.23%** | **100.00%** | **79.20%** | **46.40%** |

当前组合比 D0 提高 **5.36 个百分点**，五个模型均改善。停火单独增加 **0.91 个百分点**，超时率 2.53%→1.51%，救回 69 个原超时回合、新增 1 个失败。仍低于旧 +1 个百分点工程门槛，按明确采用决定启用。关闭额外转矩的单独优势尚不确定；触地前预判未加入。100% 仅指本批无风样本，强组合风仍是短板。

[全部 11 方案与统计口径](artifacts/control_benchmark_v3/report.md) · [结论](artifacts/control_benchmark_v3/findings.md) · [15 风况图](artifacts/control_benchmark_v3/wind_grid.png) · [逐回合数据](artifacts/control_benchmark_v3/test.csv) · [展示视频](artifacts/current_controller_v3/README.md)

## 补充实验（12 月 13 日）

- [强组合风首触诊断](artifacts/d0_hover_ablation_v1/touchdown_report.md)　统一测试中，291 次首触入台有 95 次最终失败，其中 94 次未触发稳定停火。五个模型的失败组在首次接触前均有更快的下降速度和更大的倾角中位数。
- [D0 短悬停训练消融](artifacts/d0_hover_ablation_v1/report.md)　从第④阶段检查点重新训练两组，独立测试 15,000 回合。第⑤阶段加入缓降奖励后，D0 停稳率从 76.96% 到 78.87%，配对 95% 区间为 −1.83 至 +5.51 个百分点。四个模型改善，一个下降。该对照使用新模型和新测试集，单独报告。

## 两项改动

- **在线扰动补偿**：在同学的补偿框架上，用动作后运动残差＋EMA 替代官方网络；扰动估计与纠偏反馈分开，积累 3 步后启用，近地逐渐减弱倾角修正，首次触地后关闭。保持仅横向力配置，PPO 仍观察真实姿态和角速度。这是替代补偿方法，并非完整重写 Neural-Fly。
- **稳定接地停火**：双脚接地、在平台安全范围内，速度、倾斜和旋转持续满足阈值 5 帧后不点火；失稳则交还 PPO。参数见 [当前配置](configs/current_controller.json)，不锁脚、不强制判成功。

## 运行与复现

Python 3.11–3.13；在项目根目录执行，输出目录需尚未存在：

```bash
python -m pip install -r requirements.txt
python -m lunarlander --output artifacts/my_replay --model 201 --seed 840000 --wind 20 --turbulence 2 --video
# 同模型同环境关闭停火：增加 --no-settle
python -m unittest discover -s tests -v
```

[统一比较复现步骤](development/CONTROL_BENCHMARK.md) · [五模型完整训练程序](lunarlander/study_full_pipeline.py) · [历次改动](CHANGELOG.md)。旧测试数据作为训练与溯源证据保留，不与本轮百分比拼接；当前结果以 `control_benchmark_v3` 为准。仓库不包含课程报告、PPT 或观测噪声测试。
