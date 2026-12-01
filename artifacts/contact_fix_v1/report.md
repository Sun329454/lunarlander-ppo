# 触地标志一致性修复

日期：2026-12-01。分支：`fix/contact-consistency-v1`。标签：`contact-fix-v1`。

## 结果与根因

新增 contact-v1 环境，修复同一条腿存在多个地面接触时标志被提前清除的问题。
修复环境900回合、277,224帧中，观测标志与实际接触没有不一致；目标区两种
判据也完全一致。这是在环境内部修复状态生成，不是在评估后把失败改成成功。

原监听器在任意 EndContact 时直接设 ground_contact=False，即使该腿还存在
其他接触。新监听器为每条腿维护活动地面接触集合：Begin加入、End仅移除
对应接触；集合非空就保持True。集合操作幂等，重复回调不产生负计数。

保留父类机体碰撞处理。监听器在reset首次物理推进之前安装，每次新世界重建，
不跨回合残留。沿用原力学、动作、奖励公式和终止代码；观测、触地奖励、下一步
风门控读取同一组修正状态，不在step返回后只补观测数组。

核心代码为 lunarlander/contact_env.py，注册新ID LunarLanderContact-v1。
没有修改安装目录中的Gymnasium，原LunarLander-v3保持原行为。

## 逐帧验证

六个冻结模型，各运行开发种子90000–90049，覆盖标准、组合风、纯强风三个场景。
两个环境共1,800回合；旧环境额外与P1-A逐步状态、动作和奖励核对。

| 检查 | legacy-v3 | contact-v1 |
|---|---:|---:|
| 回合数 | 900 | 900 |
| 检查帧数 | 290,718 | 277,224 |
| 标志与实际接触不一致的帧数 | 38,873 | **0** |
| 目标区两种判据不一致的回合数 | 157 | **0** |
| 历史轨迹逐步重放 | 900回合全部通过 | 不要求相同，环境已修正 |

修复环境三个场景各300回合均为零不一致，活动集合计数也等于实际接触边数量。
逐回合数据、1,800条压缩轨迹与哈希见本目录；汇总见summary.csv，复核见
verification.json。结果覆盖已测情形，不证明所有可能物理状态均无误。

## 入口与版本

- 标准train、普通evaluate、demo、compare CLI默认contact-v1。
- `--environment-version legacy-v3`明确选择旧环境。
- 旧协议未记录环境版本时，协议评估默认legacy；记录了版本的协议拒绝冲突覆盖。
- 原始四组实验runner固定legacy。P1-A/P1-B历史工具和库工厂保留legacy默认；
  新API调用需显式 `make_env(..., environment_version='contact-v1')`。
- 新风实验runner同时保存版本并传给训练、验证、评估和案例选择。
- 新配置、逐回合结果和演示记录环境版本；汇总拒绝混合不同版本。
- 历史风实验使用归档源码只读复核，默认不再覆盖audit.json。

## 其他检查

- 40项测试通过：多接触、重复回调、碰撞、重置、实际物理接触、奖励、风门控、
  种子回放、协议解析与混合版本拒绝。
- 修复环境完成32,768步继续训练流程检查；验证位于新增16,384、32,768步，
  最终更新计数264。训练与验证均为contact-v1，不作为正式训练成果。
- 普通评估入口完成12回合，新旧目标区指标一致；旧协议入口确认为legacy-v3。
- 实际录制了修复环境演示，视频和JSON标明contact-v1。
- 全部1,800条轨迹哈希、来源快照检查通过；486个历史实验文件未变化。
- 原始风实验的归档源码、模型选择与7,700回合矩阵只读核查通过。

## 使用方式与结论边界

```powershell
# 默认修复环境，现有旧权重仅用于兼容性检查
python -m lunarlander.evaluate --policies heuristic ppo_seed42 --scenarios nominal wind --episodes 10 --seed-start 90200 --output artifacts/contact_recheck

# 明确重放旧环境
python -m lunarlander.evaluate --policies heuristic ppo_seed42 --environment-version legacy-v3 --episodes 10 --seed-start 90200 --output artifacts/legacy_recheck

# 在修复环境训练新运行，不覆盖旧权重
python -m lunarlander.train --name contact_seed42 --seed 42 --steps 1048576 --environment-version contact-v1
```

修复会改变策略看到的接触状态、触地奖励数值和风施加时机，因此轨迹、回报可能
变化。旧权重能加载，但它们是在旧环境训练的。本轮证明实现一致性与历史兼容，
不能据此宣称旧模型在新环境中的正式性能提高。正式结果需要独立训练或评估，
历史成绩继续对应原环境版本。未使用新的最终测试种子，也未更换已有生产权重。
