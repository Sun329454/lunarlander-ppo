# 版本改动记录

版本名沿用实验目录或 Git 标签；`contact-v1` 是环境版本，`goal-v1` 是奖励版本，两者分别记录。

## 基线定位修正 / analysis-v2（2026-12-03，本地待确认）

- 按任务定义，将终止成功奖励与物理目标区判据一致的 `goal-v1` 设为默认奖励和后续改进基线；`original` 保留为历史对照。
- 修正此前把“是否达到 +5 个百分点性能门槛”当作“是否采用目标对齐定义”的依据。性能门槛不能决定任务定义的正确性。
- 已完成的训练、测试、门槛和原分析全部保留；`analysis_v2` 用同一批数据更新基线说明，不新增测试或改变实验结论。结果仍为主场景 +2.7 个百分点，统计区间包含零。
- 当前修复针对终止成功奖励。密集奖励与控制成本是否扭曲整体行为偏好仍需验证，不能宣称已证明整个累计奖励严格等价于成功率。

## reward-v1：目标对齐奖励（2026-12-03，本地待确认）

- 从上游 `078ea32` 继续，保留已有接触修复和实验记录。
- 移除现行观测噪声场景、噪声注入和默认噪声评估；新分析不展示已移除场景。历史冻结数据和源码保持原样，用于复核旧结论。
- 新增 `goal-v1`：目标区停稳 +100，其他无碰撞停稳 0，碰撞/越界 -100；其他密集奖励和发动机成本不变，仅支持 `contact-v1`。
- 奖励与评估共用真实地面接触判据；保留每回合原始回报和训练回报。
- 新训练默认按物理目标区成功率选择检查点，并要求标准场景验证成功率达到 90%；历史实验入口显式保留原奖励和原选点方式。
- 原奖励/目标奖励配对实验：3 个训练种子、每组新增 1,048,576 步、相同随机风分布与初始权重及优化器。验证种子 13000–13049，最终测试种子 70000–70099。
- 最终测试前锁定模型，测试不参与调参。协议、权重、逐回合结果和分析保存在 `artifacts/reward_study_v1/`。
- 正式结果：6 次训练共新增 6,291,456 步，7,700 回合最终测试。主风场目标区率 54.3%→57.0%，纯强风 39.3%→47.7%，标准场景 97.7%→100.0%。
- 主指标 +2.7 个百分点、95% 配对区间 [-7.0,+13.3]，2/3 训练种子改善，未达到预设 +5 个百分点标准。因此保留 `goal-v1` 候选，训练默认仍为 `original`；本轮两组均显式指定奖励，默认值调整不改变已完成实验。
- 新增固定种子的标准/有风对照视频；47 项自动检查、训练/选点核查和历史 486 文件校验通过。
- README 精简为当前用法、结果入口和版本索引；不新增课程报告或 PPT。

## contact-fix-v1：接触一致性（2026-12-01）

- 新环境 `LunarLanderContact-v1` 为每条腿维护活动接触集合，避免一个接触结束时错误清除其他接触。
- 900 回合、277,224 帧中未发现接触标志与实际物理接触不一致；40 项测试及短程训练流程检查通过。
- 旧环境和旧实验可复现。修复改变策略观察、触地奖励及风力门控，旧模型表现不能当作修复环境中的正式训练结论。
- [修复报告](artifacts/contact_fix_v1/report.md) · Git 标签 `contact-fix-v1`。

## p1b-v1：分层风训练（2026-11-30）

- 比较均匀随机风与四类等比例采样，6 次训练、7,700 回合最终测试。
- 在旧环境、物理接触指标下，主风场目标区率为 58% 对 51%；候选未达预设目标，保留均匀随机风。
- [结果与限制](artifacts/p1b_analysis_v1/report.md) · Git 标签 `p1b-v1`。

## p1a-v1 / analysis-v2：失败诊断与接触复核（2026-11-29～30）

- 900 个开发回合诊断；发现旧接触标志会误判目标区着陆。
- v2 增加真实 Box2D 地面接触核查和复合失败分类，保留 v1 的只读证据。
- [v1 分析目录](artifacts/p1a_analysis_v1/) · [v2 分析](artifacts/p1a_analysis_v2/report.md) · Git 标签 `p1a-v1`。

## p0-v1：评估与版本管理（2026-11-29）

- 参数预检、来源快照、分析输出隔离、按实际回合数生成图注，拒绝覆盖旧结果。
- [版本管理约定](development/VERSIONING.md) · Git 标签 `p0-v1`。

## wind-study-v1：随机风训练（2026-11-29）

- 三种子配对继续训练；25% 无扰动，75% 随机风＋湍流。保留独立测试、强度扫描和对照视频。
- 使用旧环境及旧接触标志指标，不与后续物理接触指标或修复环境直接比较。
- [实验协议](artifacts/wind_study_v1/protocol.json) · [视频入口](artifacts/wind_study_v1/demos/index.html)。

## 基础 PPO（2026-11-28）

- Gymnasium LunarLander-v3，Stable-Baselines3 PPO；随机策略、规则策略及三个 PPO 训练种子。
- 保存训练权重、验证曲线、逐回合测试和演示。原始记录作为历史证据保留，不覆盖为新实验结果。

## 参考与借鉴范围

- [Gymnasium LunarLander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)：环境、动作、原始奖励和 heuristic。
- [PPO 原论文](https://arxiv.org/abs/1707.06347)、[Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)、[RL Baselines3 Zoo 参数](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)：算法实现与参数起点。
- [StartTrek](https://github.com/Vulcaaa/StartTrek/blob/main/train.py)：每回合开关风并采样强度的思路；本项目实现独立 RNG、湍流采样与日志，没有迁入其 DQN。
- [rl-lunarlander-comparative-study](https://github.com/gmiraat-lgtm/rl-lunarlander-comparative-study)：标准 PPO 后进行随机风继续训练的研究路线；不跨任务直接比较成绩。
- [rocket-lander-rl](https://github.com/cloudynirvana/rocket-lander-rl/blob/main/src/lander/envs.py)：分开记录原始回报、结局和控制成本。历史 wind-study-v1 未引入奖励塑形；本轮 goal-v1 的具体规则由本仓库代码和协议定义。
