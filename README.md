# LunarLander 自动着陆系统

强化学习与智能决策（2026 秋）课程项目 7。使用 **PPO** 在 Gymnasium `LunarLander-v3` 中学习离散发动机控制，并比较规则策略、训练随机性及扰动下的表现。

成员：孙家桢、金珂琪。

## 仓库结构

```text
lunarlander-ppo/
├── README.md                       # 项目介绍、安装与复现说明
├── requirements.txt                # Python 依赖版本
├── lunarlander/                    # 核心实验代码（Python 包）
│   ├── __init__.py
│   ├── paths.py                    # 统一管理数据、模型和文档路径
│   ├── common.py                   # 环境、基准策略、回合运行与着陆指标
│   ├── train.py                    # PPO 训练、验证与模型保存
│   ├── evaluate.py                 # 独立测试与指标汇总
│   ├── analyze.py                  # 统计分析和结果制图
│   └── demo.py                     # 窗口演示、视频录制与状态动作遥测
├── scripts/                        # 实验组织和交付材料生成
│   ├── __init__.py
│   ├── run_experiments.py          # 同时启动四组原始训练实验
│   ├── build_report.py             # 根据实际结果生成中文报告 PDF
│   ├── prepare_slides.py           # 为展示材料导出数据
│   ├── build_slides.mjs            # 可编辑展示的 Artifact Session 回调
│   └── package_project.py          # 校验实验、生成文件哈希并打包
├── tests/
│   └── test_project.py            # 随机种子、奖励统计、截断与渲染检查
├── docs/                           # 阅读、汇报与提交材料
│   ├── 项目报告.pdf                # 12 页中文报告
│   ├── 课堂展示.pdf                # 15 页展示材料
│   ├── 答辩与演示说明.md            # 汇报安排、现场命令及问答准备
│   └── 提交前核对.md                # 学号、真实分工与个人复核清单
└── artifacts/                      # 实际运行产物，随仓库保留
    ├── runs/                       # 四组训练的配置、日志、验证记录和权重
    │   ├── ppo_seed42/
    │   ├── ppo_seed43/
    │   ├── ppo_seed44/
    │   └── ppo_noentropy_seed42/
    ├── results/                    # 逐回合测试、汇总表与统计分析
    ├── figures/                    # 从实验数据生成的五张结果图
    ├── demos/                      # 实际运行视频、截图与逐步轨迹
    │   └── index.html              # 离线视频入口
    └── checks/
        └── SHA256SUMS.txt          # 随包文件的 SHA-256 校验清单
```

根目录另有 Git 配置文件 `.gitignore`、`.gitattributes`。项目说明统一维护在本 README；答辩备忘和提交清单各保留一份 Markdown。缓存、空日志、重复说明及可再生的展示中间数据不纳入版本管理。

每个训练目录包含：

| 文件 | 用途 |
| --- | --- |
| `config.json` | 超参数、训练种子和实际依赖版本 |
| `completed.json` | 实际训练步数与耗时 |
| `best_model.zip` / `final_model.zip` | 验证集选出的模型 / 训练终点模型；正式测试使用前者 |
| `best_checkpoint.json` | 最优验证检查点的指标 |
| `validation.csv` / `validation_*.csv` | 验证曲线 / 每次验证的逐回合记录 |
| `progress.csv` / `monitor/` | PPO 优化日志 / 16 个并行环境的回合日志 |
| `stdout.log` | 训练控制台输出；如有错误，另保留 `stderr.log` |

运行链条是：**训练 → 验证集选择模型 → 独立测试 → 统计制图 → 报告与展示**。演示可直接加载已有模型。

## 项目内容与主要结果

- 三个标准 PPO 训练种子（42、43、44），每次训练 1,048,576 步。
- 一个无熵奖励对照（种子 42），采用相同训练预算。
- 随机策略、官方 heuristic 规则策略与四个训练模型，在标准、风、观测噪声场景各测试 100 回合，共 1,800 回合。
- 分别统计稳定着陆、目标区着陆和回报达到 200 分，保留逐回合数据、模型权重和真实运行视频。

以下为三个标准 PPO 模型的汇总；每个模型在每个场景测试 100 回合。回报 SD 是三个训练种子均值之间的样本标准差。

| 场景 | 平均回报 | 跨种子 SD | 平均稳定着陆率 | 平均目标区着陆率 |
| --- | ---: | ---: | ---: | ---: |
| 标准环境 | 262.4 | 7.0 | 99.7% | 97.0% |
| 风与湍流 | 85.6 | 25.4 | 39.7% | 15.7% |
| 观测噪声 | 266.6 | 5.7 | 98.7% | 97.0% |

规则策略在标准环境的稳定着陆率为 93%，目标区着陆率为 57%。PPO 在标准环境改善了目标区着陆表现，但风扰动下性能明显下降。单种子熵奖励对照属于探索性证据，不能据此推断普遍因果关系。

数据见 [逐回合记录](artifacts/results/episodes.csv)、[汇总表](artifacts/results/summary.csv) 和 [统计分析](artifacts/results/analysis.json)。完整口径及局限见 [项目报告](docs/项目报告.pdf)。

![验证集学习曲线](artifacts/figures/learning_curve.png)

## 快速开始

本次实际运行环境为 Windows、Python 3.13、CPU。依赖版本见 [requirements.txt](requirements.txt)。报告、CSV 和视频可以直接打开；随仓库提供训练权重，演示不需要重新训练。

在**仓库根目录**打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m lunarlander.demo --policy ppo_seed42 --seed 30000
```

当前原始工作区的已有环境位于仓库上一级，可直接用 `..\.venv\Scripts\python.exe` 代替以上解释器路径。这个快捷方式仅适用于当前工作区。Linux/macOS 使用虚拟环境内的 `python` 执行相同模块；Box2D 若无对应平台的预编译包，需按 Gymnasium 官方说明配置编译工具。

下载仓库后可打开 [离线演示入口](artifacts/demos/index.html)，或直接下载 [标准着陆视频](artifacts/demos/ppo_seed42_nominal_30000.mp4)。GitHub 文件页面不会运行本地 HTML 应用。

下面的命令均在仓库根目录运行，`python` 指已安装上述依赖的环境内解释器。也可以像快速开始一样使用完整的虚拟环境解释器路径。

## 演示与复现实验

```powershell
# 窗口演示：标准 PPO、风场景、规则策略
python -m lunarlander.demo --policy ppo_seed42 --seed 30000
python -m lunarlander.demo --policy ppo_seed42 --scenario wind --seed 30000
python -m lunarlander.demo --policy heuristic --seed 20000

# 录制视频、状态动作轨迹和回合结果到 artifacts/demos/
python -m lunarlander.demo --policy ppo_seed42 --seed 30000 --record

# 使用现有模型重做测试，会覆盖 artifacts/results/ 中的评估结果
python -m lunarlander.evaluate --episodes 100 --seed-start 20000

# 从测试和验证记录重新生成统计分析与图
python -m lunarlander.analyze

# 新建一次训练，保留已交付的原始运行
python -m lunarlander.train --seed 42 --name reproduction_seed42 --steps 1048576
```

同一策略、场景、种子的演示会覆盖同名轨迹和回合结果；`--record` 还会更新相应视频和截图。视频为 25 fps，环境为 50 fps，每两步取一帧，保留终止帧并停留一秒。

训练拒绝覆盖已有 `config.json` 的运行目录。评估会读取 `artifacts/runs/` 中所有已完成运行的 `best_model.zip`，新增模型后，测试结果中的策略数量也会增加。默认训练每 65,536 步执行一次验证；少于这一间隔的试运行不会产生最优验证模型。

要精确复现原始四组实验，请在一份**不含原 `artifacts/runs/`** 的代码副本中依次运行：

```powershell
python -m scripts.run_experiments
python -m lunarlander.evaluate
python -m lunarlander.demo --policy ppo_seed42 --seed 30000 --record
python -m lunarlander.analyze
python -m scripts.build_report
```

批量脚本会同时启动四个训练进程，且在启动前检查已有实验，避免覆盖原日志。内存有限时可依次运行训练模块：三个标准种子为 42、43、44；无熵对照参数为 `--seed 42 --entropy 0 --name ppo_noentropy_seed42`。分析、报告和打包脚本针对这四组原始实验设计；更改实验矩阵后应同步调整汇总与展示内容。

## 实验口径

- 验证种子为 10000–10009，测试种子为 20000–20099，演示种子从 30000 起。仅根据验证平均回报选择模型，测试时不更新权重。
- 相同测试种子用于策略间配对比较；动作不同会导致状态轨迹不同。不同平台与依赖版本可能带来数值差异。
- 训练与测试均保持 Gymnasium 原始奖励，不进行奖励重塑或观测标准化。
- **稳定着陆**：自然终止、机体休眠、无机体碰撞和水平越界。**目标区着陆**：稳定着陆且机体中心在平台横向范围内、双腿触地。回报 ≥ 200 单独报告。
- `fuel_penalty` 是发动机命令的成本代理，不是物理燃料消耗；终止奖励会覆盖当步奖励。
- 风场景开启 `wind_power=15`、`turbulence_power=1.5`。噪声场景仅对策略读到的前 6 个观测分量加入独立 N(0, 0.03²) 噪声；轨迹 CSV 保留真实环境状态。
- Wilson 区间描述固定模型的回合成功率，不包含重新训练的不确定性。三个训练种子与同一模型的 100 个测试回合属于不同层次。

## 报告、展示与打包

直接阅读 [中文报告](docs/项目报告.pdf)、[课堂展示](docs/课堂展示.pdf) 和 [答辩与演示说明](docs/答辩与演示说明.md)。

```powershell
# 根据已保存的数据和图重新生成 docs/项目报告.pdf
python -m scripts.build_report

# 导出展示所需的本机中间数据（不提交 Git）
python -m scripts.prepare_slides

# 使用现有 PDF 打包到仓库上一级，并更新文件哈希清单
python -m scripts.package_project
```

报告构建使用 Windows 的黑体和 Arial 字体；其他系统重新构建前需修改字体路径。已有 PDF 可直接阅读。报告源内容维护在 `scripts/build_report.py`，不另存重复的 HTML 报告。

`scripts/build_slides.mjs` 是 Artifact Session 的展示构建回调，并非直接用 Node 运行即可生成 PDF 的脚本。先调用 `addMethods`，再调用 `addResults`；后者接收 `prepare_slides` 生成的 `artifacts/results/slides_data.json`。该文件包含本机绝对路径，应按需生成。现有展示 PDF 可以直接使用；若已有新的 15 张 `slide-1.png` 至 `slide-15.png` 渲染图，可通过 `python -m scripts.package_project --slide-images <图片目录>` 更新展示 PDF 后打包。

打包脚本会检查原始 1,800 回合测试矩阵、着陆标记和 PDF，生成 [SHA-256 清单](artifacts/checks/SHA256SUMS.txt) 并检查压缩包完整性；清单路径均相对于仓库根目录，清单不对自身计算哈希。使用 `--output <仓库外的zip路径>` 可指定输出位置。

## 外部资源与 AI 使用

环境与规则策略来自 [Gymnasium](https://gymnasium.farama.org/environments/box2d/lunar_lander/)，PPO 核心实现使用 [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)，参数起点参考 [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)。算法论文为 [Schulman 等（2017），Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)。

项目新增实验组织、验证与测试种子隔离、着陆指标、扰动测试、遥测和分析脚本；没有声称从零实现 PPO，也没有使用下载的预训练权重。

代码、实验执行、分析和文稿使用了 AI 辅助。课程提交前，两位成员需完成本人理解与复核，并补充真实分工、学号和个人分析。具体见 [提交前核对](docs/提交前核对.md)。
