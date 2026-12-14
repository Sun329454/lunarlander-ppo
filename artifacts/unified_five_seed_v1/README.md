# 五种子从零重训与统一评测

本轮于2026年12月14日完成，训练种子201–205。每种子30个节点，四组完全相同配置共享结果，实际130次训练，共74,711,040步。逐版本正式评测427,500回合，在线控制正式评测82,500回合，另有4,500回合控制增益验证。两类正式评测独立计算。

前段模型从本轮对应父模型分支训练，未使用历史权重。各项改动设置同父模型、同追加步数的直接对照。D0窗口与后段各262,144步，其单网络对照追加524,288步。所有节点采用固定最终检查点。

[全部前段版本与18项配对比较](front_versions_report.md) · [训练协议](protocol.json) · [训练审计](training_audit.json) · [推理审计](inference_audit.json)

## 在线控制结果

以下各行均为同一批新D0模型，friction-v1，15种风况等权，每方案7,500回合。强组合风一列每方案500回合。

| 方案 | 平均停稳率 | 强组合20/2 | 超时率 |
|---|---:|---:|---:|
| D0 | 81.84% | 46.00% | 2.35% |
| EMA 双通道 | 85.05% | 48.60% | 2.01% |
| 仅横向力 | 86.93% | 51.80% | 1.65% |
| 横向力＋预判＋停火 | 87.08% | 52.40% | 1.23% |
| 横向力＋预判 | 86.39% | 50.80% | 1.92% |
| 横向力＋接地停火 | 87.48% | 53.20% | 1.11% |
| Neural-Fly 复合 | 81.69% | 44.80% | 2.47% |
| 常数基补偿 | 85.53% | 49.20% | 1.92% |
| Neural-Fly 预测 | 81.24% | 42.20% | 2.56% |
| Neural-Fly 复合＋停火 | 82.43% | 46.20% | 1.73% |
| D0＋停火 | 82.57% | 47.40% | 1.61% |

| 候选相对对照 | 差值pp | 区间等级 | 配对区间pp | 改善模型 |
|---|---:|---:|---:|---:|
| Neural-Fly 复合 对 D0 | -0.15 | 98.75% | [-3.72, +2.72] | 3/5 |
| EMA 双通道 对 Neural-Fly 复合 | +3.36 | 98.75% | [+0.76, +6.21] | 5/5 |
| 仅横向力 对 EMA 双通道 | +1.88 | 98.75% | [+0.16, +3.73] | 5/5 |
| 横向力＋接地停火 对 仅横向力 | +0.55 | 98.75% | [+0.00, +1.48] | 4/5 |
| 横向力＋接地停火 对 D0 | +5.64 | 95.00% | [+2.69, +9.16] | 5/5 |

最终组合比D0平均提高5.64个百分点，探索性95%区间为[+2.69,+9.16]。接地停火独立增量为+0.55个百分点，校正区间下界为0，独立收益仍不确定。前段18项比较在各测试物理条件内使用Bonferroni校正的99.7222%区间，四项预设控制比较为98.75%，最终组合对D0为探索性95%。均采用20,000次模型与环境种子交叉配对bootstrap，保留风况整组。共享Neural-Fly表征未重复拟合带来的不确定性不在区间内。

## 完整记录与复核

完整记录归档三个32 MiB以内的分片（见[archive.json](archive.json)）包含formal目录全部8,218个文件，含150条节点记录、所有模型权重、优化器状态、训练进度、各环境monitor、标定与表征数据、所有分块及合并评测。原始文件逐一核对SHA-256，见[record_manifest.json](record_manifest.json)。未收入开发缓存和失败的小规模验证目录。

[逐版本回合CSV.gz](episodes.csv.gz) · [在线控制回合CSV.gz](controls/test.csv.gz) · [控制验证CSV.gz](controls/validation.csv.gz) · [运行主日志](formal.log) · [监督退出状态](run_status.json)

CSV使用无损gzip压缩。pandas.read_csv可直接读取.csv.gz文件。SHA256SUMS核验发布文件，record_manifest.json核验解压后的原始文件。gzip解压后评测CSV哈希必须与evaluation_completed.json、controls/test_completed.json一致。

```python
import pandas as pd
df = pd.read_csv("artifacts/unified_five_seed_v1/episodes.csv.gz")
main = df[df.physics == "friction-v1"]
print(main.groupby("version").success.mean())
```

原始协议保留了运行机器的绝对路径，作为不可修改的历史记录。现有结果可直接读取与核验；重新训练会在新输出目录生成相应路径，使用仓库根目录中的统一入口。

```sh
python -m lunarlander.study_unified all --output artifacts/unified_five_seed_reproduction --workers 3
```

## 验证与限制

完整功能验证跑通训练、输入扩维、标定、表征拟合、控制验证与11方案评测。120项测试通过，正式模型在验证轨迹的102,866次决策均与PyTorch动作一致。运行时出现NumPy矩阵乘法警告，警告与每模型计数均保留。非有限输入、隐藏状态和输出会停止推理，本轮未触发。

本轮固定最终检查点，部分历史实验按验证选择最佳模型，因此新旧批次分别报告。主表测试物理统一为高摩擦。接触修复、摩擦变化的结果需结合训练与测试条件解释。测试种子只固定初始条件，不保证不同动作路径使用完全相同的后续随机噪声。模型只有五个，不能将回合数视作独立训练样本数。

归档按文件名顺序合并后解压。合并文件的SHA-256见archive.json。

```sh
cat complete_training_records.tar.gz.part01 complete_training_records.tar.gz.part02 complete_training_records.tar.gz.part03 > complete_training_records.tar.gz
tar -xzf complete_training_records.tar.gz
```
