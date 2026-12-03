# LunarLander：PPO 自动着陆与风扰动鲁棒性

强化学习与智能决策（2026 秋）项目 7。成员：孙家桢、金珂琪。

项目使用 Stable-Baselines3 PPO 控制 Gymnasium `LunarLander-v3` 的四种离散发动机动作。研究主线是：**标准环境能否可靠着陆 → 遇到风和湍流后如何失效 → 随机风训练能否改善表现，以及付出什么代价。**

仓库保留训练与评估代码、模型、逐回合结果、图表和真实运行视频。课程报告、PPT 及其生成工具不纳入当前仓库。

## 触地一致性修复：contact-v1

现已修复“同一条腿的一个接触结束，就清除整条腿触地标志”的问题。新环境
`LunarLanderContact-v1` 用每条腿的活动地面接触集合维护状态，最后一个接触
结束才清除标志；监听器在 reset 的首次物理步之前安装，每次重置重新创建。
观测、奖励中的触地项、下一步风门控和成功判定使用同一组修正标志。
没有修改已安装的 Gymnasium，也没有在 step 返回后只补观测值。

| 入口 | 默认环境 |
|---|---|
| `lunarlander.train`、普通 `evaluate --policies`、`demo`、`compare` | `contact-v1` |
| 旧协议没有 environment_version 字段的 `evaluate --protocol` | `legacy-v3` |
| 原始实验 runner、P1-A/P1-B 历史诊断与对照模块 | `legacy-v3` |
| Python 库 `make_env()` | 保留 legacy 默认；新代码请显式指定 contact-v1 |

```powershell
# 新入口默认使用修复环境；现有旧权重用于兼容性检查
python -m lunarlander.evaluate --policies heuristic ppo_seed42 --scenarios nominal wind --episodes 10 --seed-start 90200 --output artifacts/contact_recheck
python -m lunarlander.demo --policy ppo_seed42 --seed 90200

# 按历史环境重放；两个版本的结果分目录保存
python -m lunarlander.evaluate --policies heuristic ppo_seed42 --environment-version legacy-v3 --episodes 10 --seed-start 90200 --output artifacts/legacy_recheck

# 冻结模型的逐帧修复审计，使用开发种子
python -m scripts.check_contact_fix --output artifacts/contact_fix_reproduction --workers 3

# 只读校验原始风实验的归档源码与旧结果
python -m scripts.verify_wind_study --study artifacts/wind_study_v1 --source-snapshot artifacts/p1a_diagnosis_v1/source/lunarlander
```

Python API：`make_env('wind', environment_version='contact-v1')`，然后把环境传给
`episode(..., env=env)`，使用完毕关闭环境。也可先导入
`lunarlander.contact_env`，再通过 Gymnasium 创建 `LunarLanderContact-v1`。

修复验证覆盖修复环境900回合、277,224帧：接触集合、物理接触与标志不一致均为0，
两种目标区口径也完全一致；旧环境900回合逐步重放与历史记录相同。
详细证据见 [修复报告](artifacts/contact_fix_v1/report.md)。

修复会改变触地奖励值、策略输入和风施加时机，因此这是新的环境版本。
旧权重和历史成绩保持不变，旧成绩仍对应 legacy-v3；在新环境中的正式效果需
重新训练或独立评估。每次新训练/评估会记录环境版本及源码快照，汇总拒绝混合
同一策略/场景下的不同环境版本。

## 新增实验：受控的随机风继续训练

两组分别使用训练种子 42、43、44；同一个种子的两组从**完全相同的原始训练终点模型及 optimizer state**出发。这样比较的是训练环境的变化，而不是额外训练时间的变化。

| 项目 | 标准环境继续训练（control） | 随机风继续训练（DR） |
| --- | --- | --- |
| 初始训练 | 已有标准环境模型，1,048,576 步 | 同一份模型与优化器状态 |
| 新增训练预算 | 1,048,576 步 | 1,048,576 步 |
| 每条训练路线总预算 | 2,097,152 步 | 2,097,152 步 |
| 训练环境 | 无风、无湍流 | 每回合 25% 概率无扰动；其余回合独立采样 wind ∼ U(0,20)、turbulence ∼ U(0,2) |
| 算法、网络、奖励 | 相同 PPO、64×64 Tanh 网络、Gymnasium 原始奖励 | 相同 |
| 模型选择 | 标准环境与固定风场景的验证平均原始回报，等权 | 相同 |
| 验证种子 | 11000–11009，每场景 10 回合 | 相同 |
| 最终测试种子 | 40000–40099，每场景 100 回合 | 相同 |

这是一项 **Domain Randomization 继续训练实验**。风参数在每回合 reset **之前**抽取，使用与地形、初始推力分离的随机数流；风的演化、动力学、观测和奖励仍由 Gymnasium 提供。没有复制其他项目的算法实现，也没有使用外部预训练权重。

每新增 65,536 步在**优化器更新后**验证；训练结束的最后一次更新也纳入模型选择。验证标准在训练前固定，最终测试不用于挑选检查点或调参。完整计划见 [protocol.json](artifacts/wind_study_v1/protocol.json)。

表中的步数指训练环境交互，验证与测试另计。两组均保留所有训练终点模型和按验证规则选出的模型。

### 实验结果

本轮新增六次继续训练，共 **6,291,456 个训练环境交互步**；完成 **7,700 个独立测试回合**（7 个策略 × 11 个场景 × 100 回合）。下表为三训练种子的均值，回报后的 ± 为种子均值之间的样本标准差。

| 场景 | 标准继续训练：回报 | 随机风继续训练：回报 | 标准继续训练：目标区率 | 随机风继续训练：目标区率 |
| --- | ---: | ---: | ---: | ---: |
| 标准环境 | 273.4 ± 5.0 | 254.4 ± 2.5 | 95.7% | 95.3% |
| 风与湍流（15，1.5） | 148.1 ± 26.2 | 176.6 ± 21.3 | 22.7% | 34.0% |
| 强组合（20，2） | 28.7 ± 6.2 | 79.4 ± 7.0 | 8.0% | 13.0% |

风与湍流主场景的分种子结果：

| 训练种子 | 标准继续训练目标区率 | 随机风继续训练目标区率 | 差值 |
| --- | ---: | ---: | ---: |
| 42 | 21% | 26% | +5 个百分点 |
| 43 | 27% | 31% | +4 个百分点 |
| 44 | 20% | 45% | +25 个百分点 |

**结果解释：**随机风训练在这三个种子上的风场景目标区率平均提高 **11.3 个百分点**，平均回报提高 **28.5**；机体碰撞率从 **36.0% 降到 19.7%**。但目标区率差值的配对 bootstrap 95% 区间为 **−2.3 至 +26.3 个百分点**，仍包含零差异；只有三个训练种子，不能据此声称已证明稳定、普遍的提升。回报差值的对应区间为 **+4.8 至 +52.7**。

**代价与剩余问题：**标准环境目标区率基本持平（95.7% → 95.3%），平均回报下降 19.0；发动机成本代理在标准环境从 34.3 增至 52.9，在风场景从 32.3 增至 48.9。风场景仍有 **40.3%** 回合停稳但未满足目标区着陆条件。纯风强度达到 20 时，随机风组目标区率为 **16.3%**，低于对照的 **17.7%**，也低于规则策略的 **30.0%**。目前的收益主要体现在减少碰撞、应对湍流，强风下精准落点与控制效率仍是后续改进重点。

以上均是本项目实际运行结果。规则策略在同一批风测试种子上回报为 98.6、目标区率为 21.0%。这些结果不与其他仓库采用不同动作空间、预算或成功口径的成绩直接比较。

证据：[逐回合记录](artifacts/wind_study_v1/evaluation/episodes.csv) · [分模型汇总与 Wilson 区间](artifacts/wind_study_v1/evaluation/summary.csv) · [跨种子汇总](artifacts/wind_study_v1/evaluation/aggregate.csv) · [配对统计](artifacts/wind_study_v1/evaluation/analysis.json) · [实验完整性核查](artifacts/wind_study_v1/audit.json)。

![随机风训练收益与代价](artifacts/wind_study_v1/figures/main_comparison.png)

![风力与湍流强度扫描](artifacts/wind_study_v1/figures/strength_sweep.png)

另见 [失败类型组成](artifacts/wind_study_v1/figures/failure_modes.png) 和 [验证曲线](artifacts/wind_study_v1/figures/validation_curve.png)。

### 对照视频

视频两侧使用相同环境种子，左侧为标准继续训练，右侧为随机风继续训练；均使用预先固定的训练种子 42。先结束的一侧保持最终画面，不改变另一侧播放速度。

- [风中改善案例](artifacts/wind_study_v1/demos/wind_improvement/comparison.mp4)：种子 30008，对照机体碰撞，随机风策略落到目标区。
- [仍会失败的案例](artifacts/wind_study_v1/demos/wind_remaining_failure/comparison.mp4)：种子 30000，对照成功，随机风策略停在目标区外。
- [标准环境对照](artifacts/wind_study_v1/demos/nominal_fixed/comparison.mp4)：种子 30000，两侧均完成目标区着陆。

改善与失败视频分别选择演示种子 30000–30019 中第一个满足对应条件的案例，选择规则和全部候选回合见 [selection.json](artifacts/wind_study_v1/demos/selection.json) 与 [candidate_episodes.csv](artifacts/wind_study_v1/demos/candidate_episodes.csv)。它们用于解释策略行为，不代表未经筛选的成功率。下载后可打开 [离线视频入口](artifacts/wind_study_v1/demos/index.html)；GitHub 文件页面不运行 HTML。

## 目录

```text
lunarlander/
  common.py          环境、规则基线、回合运行、着陆与接触指标
  randomization.py   每回合风与湍流随机化
  train.py           从零训练或继续训练，验证与模型保存
  evaluate.py        显式选择模型，独立输出目录，逐回合评估和置信区间
  analyze_wind.py    多种子对照、扰动曲线、失败组成、配对统计
  demo.py            实时遥测、暂停/重播/慢速演示、视频录制
  compare.py         相同初始条件的双画面对照视频
  analyze.py         原始实验分析
scripts/
  run_wind_study.py   启动新的六组配对实验并保存协议
  verify_wind_study.py 检查预算、模型选择、数据完整性及来源哈希
  make_wind_demos.py  按公开规则选择改善与失败案例，生成对照视频
  check_integrity.py  检查仓库文件 SHA-256
  run_experiments.py  原始四组训练入口
tests/               环境、随机化、验证时点和防覆盖检查
artifacts/
  wind_study_v1/     本轮改进：协议、六组训练、评估、图表、对照视频
  runs/             原始三组 PPO 和单种子无熵对照
  results/          原始 1,800 个测试回合
  figures/          原始实验图表
  demos/            原始运行视频
  checks/           文件完整性与测试记录
```

原始噪声测试和单种子熵奖励对照保留为探索性记录，不作为本轮抗风改进的主要证据。原始数据没有被新实验覆盖。

## 安装与快速演示

实际运行环境：Windows、Python 3.13、CPU，版本见 [requirements.txt](requirements.txt)。在仓库根目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m lunarlander.demo --policy ppo_seed42 --seed 30000
```

下文中的 `python` 指已安装依赖的解释器。当前原始工作区的环境位于仓库上一级，可用 `..\.venv\Scripts\python.exe`；这只是本机快捷方式。Linux/macOS 使用各自虚拟环境中的 Python。Box2D 没有对应平台预编译包时，需要编译工具。

加载新的随机风模型：

```powershell
python -m lunarlander.demo --model artifacts/wind_study_v1/runs/dr_seed42/best_model.zip --label PPO-DR --scenario wind --seed 30000 --speed 0.5
```

窗口实时显示动作、回报、水平位置、垂直速度、姿态角和触地状态。**空格暂停，R 重播，Esc 退出**；`--speed 0.5` 为半速。实时演示不覆盖已有记录。

录制一段新视频（输出同名文件时会拒绝覆盖）：

```powershell
python -m lunarlander.demo --model artifacts/wind_study_v1/runs/dr_seed42/best_model.zip --label PPO-DR --scenario wind --seed 30000 --record --output artifacts/my_demo --name dr_wind
```

视频为 25 fps，物理环境为 50 Hz，每两步录一帧并保留终止帧；结束画面停留一秒。录制的状态和动作由真实仿真产生。

## 复现新的实验

```powershell
# 六组继续训练，输出到新目录；不会覆盖交付的 wind_study_v1
python -m scripts.run_wind_study --output artifacts/wind_reproduction --workers 6 --environment-version legacy-v3

# 按实验开始时保存的协议，显式评估指定模型
python -m lunarlander.evaluate --protocol artifacts/wind_reproduction/protocol.json --output artifacts/wind_reproduction/evaluation --workers 6

# 从完整测试数据制图与计算统计量
python -m lunarlander.analyze_wind --study artifacts/wind_reproduction --output artifacts/wind_reproduction_analysis_v1

# 核查配对设计、验证选择、完整测试矩阵和数据口径
python -m scripts.verify_wind_study --study artifacts/wind_reproduction

# 制作独立于最终测试集的对照演示
python -m scripts.make_wind_demos --study artifacts/wind_reproduction
```

训练脚本需要原始三个 `final_model.zip`，这些文件已随仓库保留。新目录在运行前必须不存在；可减少 `--workers` 降低 CPU/内存占用。每次评估保存模型 SHA-256、协议哈希、场景参数、种子和代码来源信息；不再自动把目录里所有模型混入评估。

仅重测原始模型：

```powershell
python -m lunarlander.evaluate --policies heuristic ppo_seed42 ppo_seed43 ppo_seed44 --environment-version legacy-v3 --scenarios nominal wind --episodes 100 --seed-start 20000 --output artifacts/original_recheck
```

单独训练：

```powershell
# 从零训练标准 PPO
python -m lunarlander.train --seed 42 --name new_nominal_seed42 --steps 1048576 --environment-version contact-v1

# 从已有模型继续进行随机风训练
python -m lunarlander.train --seed 42 --domain randomized --init-model artifacts/runs/ppo_seed42/final_model.zip --run-dir artifacts/new_dr_seed42 --steps 1048576 --validation-scenarios nominal wind --validation-seed-start 11000
```

新训练流程修正了验证时点，原始历史日志仍保留当时的规则。因此原始检查点选择与新流程并非逐项相同；本轮两组使用相同的新流程，原始实验用于说明研究动机。

图表使用黑体（中文）和 Arial（西文），文字与坐标轴为黑色。其他系统重新制图时需要提供这些字体；模型训练和评估不依赖字体。原始 `SHA256SUMS.txt` 属于交付时的版本；代码升级后可运行 `python -m scripts.check_integrity --artifacts-only` 核对历史实验文件。完整交付校验应在相应基线版本运行。

## P0：评估、分析与版本管理

评估必须指定 `--policies` 或 `--protocol`，分析也必须指定新的 `--output`。
输出目录已存在时拒绝执行；失败后保留现场，换一个新目录重试。分析不会再把
`analysis.json`、汇总表和图表写回输入实验。旧实验文件保持原样。

```powershell
# 小规模开发验证，使用开发种子；不要用最终测试集调参
python -m lunarlander.evaluate --policies heuristic ppo_seed42 --scenarios nominal wind --episodes 2 --seed-start 90000 --workers 1 --output artifacts/dev_eval_v1
python -m lunarlander.analyze --results artifacts/dev_eval_v1 --output artifacts/dev_analysis_v1

# 只重新分析已交付的原始数据，结果另存
python -m lunarlander.analyze --output artifacts/original_analysis_v2

# 只重新分析已交付的风实验，结果另存
python -m lunarlander.analyze_wind --study artifacts/wind_study_v1 --output artifacts/wind_analysis_v2
```

评估和分析的新目录附带 `provenance.json` 与 `source/`：Git commit、未提交改动状态、
依赖版本、执行时的包源码快照及其 SHA-256。分析另存 `inputs.json` 和
`captions.json`，记录输入文件哈希和根据数据生成的图注；成功后才写 `completed.json`。
原始实验分析支持显式 `--results`、`--runs`、`--demos` 路径和实际存在的策略集合。
若另选训练目录，应通过 `--runs` 指向它；验证曲线回合数来自对应运行配置。

Git 管代码，独立实验目录管数据；每次正式实验从干净提交启动，另存新结果，
不修改旧结果来适配新代码。分支、标签和回退命令见
[版本管理说明](development/VERSIONING.md)。

## 评估口径与局限

P1-B 分层随机化对照（新输出目录必须不存在）：

```powershell
python -m lunarlander.study_p1b train --output artifacts/p1b_stratified_v1 --workers 3
python -m lunarlander.study_p1b evaluate --study artifacts/p1b_stratified_v1 --workers 3
python -m lunarlander.analyze_p1b --study artifacts/p1b_stratified_v1 --output artifacts/p1b_analysis_v1
```

两组各用训练种子 42/43/44，从相同的原始终点权重与优化器状态继续训练相同预算。
uniform 保留 25% 无扰动、75% 联合随机风/湍流；stratified 改成无扰动、纯风、
纯湍流、组合各 25%。不修复接触标志，也不改变观测、奖励或动力学。
新主指标 `physical_pad_success` 独立读取双腿实际 Box2D 地面接触，原
`pad_success` 仍同时保留。新指标不能与历史旧口径直接比较。
固定的验证规则、模型选择与最终测试协议见每次实验的 protocol.json；
`--smoke` 仅用于小规模流程检查，使用开发种子，不占用正式保留测试种子。

本轮已完成六次训练（新增6,291,456步）和7,700回合保留测试。组合风的新物理
接触目标区率：uniform58%，stratified51%；碰撞率19.7%→29.0%。候选未达到
预定目标，不替换基线。旧标志口径反而从28.3%升到31.7%，说明只看旧指标会
误判方向。详细预算、区间、代价与完整证据见
[P1-B 对照报告](artifacts/p1b_analysis_v1/report.md)。

P1-A 开发诊断可用以下命令重跑，两个输出目录必须不存在：

```powershell
python -m lunarlander.diagnose --output artifacts/p1a_diagnosis_v1 --workers 3
python -m lunarlander.audit_contacts --diagnosis artifacts/p1a_diagnosis_v1 --output artifacts/p1a_contact_audit_v1 --workers 3
python -m lunarlander.analyze_diagnostics --diagnosis artifacts/p1a_diagnosis_v1 --contact-audit artifacts/p1a_contact_audit_v1 --output artifacts/p1a_analysis_v2
python -m scripts.verify_p1a --diagnosis artifacts/p1a_diagnosis_v1 --contact-audit artifacts/p1a_contact_audit_v1 --analysis artifacts/p1a_analysis_v2
```

诊断使用六个已有模型、标准/组合风/纯强风三个场景，以及开发种子
90000–90049，共 900 回合；不训练、不挑选新检查点。遥测回调仅读取平台几何、
接触与状态。低空统计限于首次腿触地前的 `0 <= y <= 0.3`（环境缩放单位）。
统计表分别给出全部回合和接触过地面的回合作为分母的离地比例。
平台内外判定针对机体中心，触地状态不是两只脚都在平台内的证明。
诊断表和按固定规则选出的轨迹用于提出假设，不是新的最终效果检验。

本轮已完成 900 回合诊断及同轨迹的 900 回合只读接触审计。重要发现：组合风下
DR 的 71 次停稳未达原口径回合中，37 次中心在平台内但腿部观测标志不完整；
这 37 次最终均有双腿 Box2D 地面接触。因此不能把它们直接当成落点或接触控制
失败。环境接触标志也参与观测、奖励和风的施加条件；本轮保留原指标，仅报告
影子口径，不修改环境、不重写历史结果。详细诊断与局限见
[P1-A 报告](artifacts/p1a_analysis_v2/report.md)。

- **主指标：风与湍流（wind=15、turbulence=1.5）下的目标区着陆率。** 同时检查标准环境表现。
- **稳定着陆**：自然终止、机体休眠、没有机体碰撞或水平越界。**目标区着陆**：稳定着陆，机体中心位于平台横向范围内，并且双腿触地。该口径不等同于“两只脚坐标均在平台内”。
- 原始环境回报、回报 ≥ 200、稳定着陆和目标区着陆分别记录；它们不能互相替代。
- 互斥结局优先级：碰撞 → 越界 → 目标区着陆 → 目标区外停稳 → 超时 → 其他。目标区外停稳也包括稳定后未满足双腿触地条件的回合。
- `fuel_penalty = 0.3 × main_steps + 0.03 × side_steps` 是发动机命令成本代理，不是实测燃料，也不是终止步奖励的精确拆分。
- 首次触地速度与姿态取第一次接触前一帧，速度采用环境缩放单位；`airborne_after_contact` 统计有接触到完全离地的切换次数。它们用于失败诊断，不是独立的软着陆判据。
- 压力测试分别扫描纯风 5/10/15/20、纯湍流 0.5/1/1.5/2，并评估组合（20,2）。这些强度位于训练分布的范围或边界内；本实验不证明任意极端风况的泛化。
- 固定模型的成功率提供 Wilson 95% 区间；组均值的 SD 描述三个训练种子的差异。配对 bootstrap 同时重采样训练种子与共同测试种子。只有三个独立训练种子，区间与结论应谨慎解释。
- 不同策略在相同种子下共享环境初始随机条件，但控制动作不同会产生不同轨迹。跨平台、依赖版本变化可能带来数值差异。
- 三个初始模型均由既有标准训练得到，结论适用于这组继续训练设置，不直接等同于“从零随机化训练也有相同收益”。

## 参考与借鉴范围

- [Gymnasium LunarLander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)：环境、四种动作、原始奖励和官方 heuristic。
- [PPO 原论文](https://arxiv.org/abs/1707.06347)、[Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)、[RL Baselines3 Zoo 参数](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)：算法实现与参数起点。
- [StartTrek 的训练代码](https://github.com/Vulcaaa/StartTrek/blob/main/train.py)：参考每回合开关风并采样风强度的思路。本项目自行实现独立 RNG、湍流随机化、参数日志和回放检查；保留 PPO，未迁入其 DQN。
- [rl-lunarlander-comparative-study](https://github.com/gmiraat-lgtm/rl-lunarlander-comparative-study)：参考标准 PPO 后进行风随机化微调的研究路线。对方任务实现与成功口径不同，其成绩不与本项目横向比较。
- [rocket-lander-rl 的环境封装](https://github.com/cloudynirvana/rocket-lander-rl/blob/main/src/lander/envs.py)：参考分开记录原始回报、结局和控制成本的实验方法。本轮保留原始奖励，没有加入其奖励塑形。

本轮优先做环境随机化对照；奖励塑形、Optuna 搜索、循环策略和补充熵奖励消融留作后续研究，避免同时改变多个因素。

代码实现、实验执行与分析使用 AI 辅助。PPO 核心来自 SB3；两位成员仍需自行理解、复核，并在课程材料中填写真实分工和个人分析。
