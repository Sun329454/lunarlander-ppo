# LunarLander 自动着陆系统

强化学习与智能决策（2026 秋）课程项目 7。使用 **PPO** 在 Gymnasium `LunarLander-v3` 中学习离散发动机控制，并比较规则策略、训练随机性及扰动下的表现。

成员：孙家桢、金珂琪。

## 项目内容

- 三个标准 PPO 训练种子（42、43、44），每次训练 1,048,576 步。
- 一个无熵奖励对照（种子 42），采用相同训练预算。
- 随机策略、官方 heuristic 规则策略与四个训练模型，在标准、风、观测噪声场景各测试 100 回合，共 1,800 回合。
- 分别统计稳定着陆、目标区着陆和回报达到 200 分，保留逐回合数据、模型权重和真实运行视频。

## 主要结果

以下为三个标准 PPO 模型的汇总；每个模型在每个场景测试 100 回合。回报 SD 是三个训练种子均值之间的样本标准差。

| 场景 | 平均回报 | 跨种子 SD | 平均稳定着陆率 | 平均目标区着陆率 |
| --- | ---: | ---: | ---: | ---: |
| 标准环境 | 262.4 | 7.0 | 99.7% | 97.0% |
| 风与湍流 | 85.6 | 25.4 | 39.7% | 15.7% |
| 观测噪声 | 266.6 | 5.7 | 98.7% | 97.0% |

规则策略在标准环境的稳定着陆率为 93%，目标区着陆率为 57%。PPO 在标准环境改善了目标区着陆表现，但风扰动下性能明显下降。单种子熵奖励对照属于探索性证据，不能据此推断普遍因果关系。

数据见 [逐回合记录](results/episodes.csv)、[汇总表](results/summary.csv) 和 [统计分析](results/analysis.json)。完整口径及局限见 [项目报告](项目报告.pdf)。

![验证集学习曲线](figures/learning_curve.png)

## 快速开始

本次实际运行环境为 Windows、Python 3.13、CPU。依赖版本见 [requirements.txt](requirements.txt)。

在项目目录打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_project.py
.\.venv\Scripts\python.exe demo.py --policy ppo_seed42 --seed 30000
```

随仓库提供训练权重，演示不需要重新训练。Linux/macOS 使用虚拟环境内的 `python` 执行相同脚本；Box2D 若无对应平台的预编译包，需按 Gymnasium 官方说明配置编译工具。

离线观看可下载仓库后打开 [演示入口](demo/index.html)。GitHub 文件页面不会直接运行本地 HTML 应用，也可直接下载 [标准着陆视频](demo/ppo_seed42_nominal_30000.mp4)。

## 复现实验

```powershell
# 使用现有模型重做测试；会覆盖 results/ 中的评估结果
.\.venv\Scripts\python.exe evaluate.py --episodes 100 --seed-start 20000

# 重新生成数据图和统计结果
.\.venv\Scripts\python.exe analyze.py

# 新建一次训练，保留已交付的原始运行
.\.venv\Scripts\python.exe train.py --seed 42 --name reproduction_seed42 --steps 1048576
```

`train.py` 拒绝覆盖已有运行目录。`evaluate.py` 会评估 `runs/` 中所有已完成运行；新增模型后，结果中的策略数量也会增加。精确重现原始四组实验时，应在不含原 `runs/` 的代码副本中运行 `run_experiments.py`。完整操作见 [运行说明](README.txt)。

验证种子为 10000–10009，测试种子为 20000–20099，演示种子从 30000 起。仅根据验证集选择模型，测试时不更新权重。不同平台和依赖版本可能带来数值差异。

## 目录说明

| 文件或目录 | 内容 |
| --- | --- |
| `common.py` | 环境、基准策略调用及着陆指标 |
| `train.py` / `run_experiments.py` | PPO 训练与四组实验组织 |
| `evaluate.py` / `analyze.py` | 独立测试、统计与制图 |
| `demo.py` | 窗口演示、视频录制及状态动作遥测 |
| `test_project.py` | 随机种子、截断、渲染和指标检查 |
| `runs/` | 配置、训练日志、验证记录和权重 |
| `results/` / `figures/` | 测试数据与结果图 |
| `demo/` | 视频、最终画面、逐步轨迹 |
| [项目报告.pdf](项目报告.pdf) | 12 页中文报告 |
| [课堂展示.pdf](课堂展示.pdf) | 15 页展示材料 |
| [答辩与演示说明.txt](答辩与演示说明.txt) | 汇报安排、现场演示命令及问答准备 |

`build_report.py` 使用 Windows 字体路径。其他系统重新构建报告前需要配置黑体和 Arial；已有 PDF 可直接阅读。

## 外部资源与 AI 使用

环境与规则策略来自 [Gymnasium](https://gymnasium.farama.org/environments/box2d/lunar_lander/)，PPO 核心实现使用 [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)，参数起点参考 [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)。算法论文为 [Schulman 等（2017），Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)。

项目新增实验组织、验证与测试种子隔离、着陆指标、扰动测试、遥测和分析脚本；没有声称从零实现 PPO，也没有使用下载的预训练权重。

代码、实验执行、分析和文稿使用了 AI 辅助。课程提交前，两位成员需完成本人理解与复核，并补充真实分工、学号和个人分析。具体见 [提交前核对](提交前核对.txt)。
