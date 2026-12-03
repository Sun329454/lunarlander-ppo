# 代码与实验版本管理

## v2.0.0 发布整理

2026-12-03 的奖励对齐与风训练优化以一个提交和 `v2.0.0` 标签发布。
原实验目录名继续保留，用于区分环境版本、奖励版本和训练方案。

本次按用户指定的研究范围整理了历史材料。当前校验清单描述发布后保留的文件，
历史权重与 reward-v1 / wind-focus-v1 的训练和评估数值保持不变。
经过整理的源码副本在 `provenance.json` 中分别记录 `source_sha256`（保留副本）
与 `executed_source_sha256`（原执行指纹），不再将两者视为字节完全相同。
下文是先前版本的工作记录，关于原始清单与不改写副本的约定需结合本次整理说明阅读。

## 当前改动

- 上游基线：`7f2fa77`（已含随机风研究）。
- 本地基线标签：`baseline/pre-p0-20261129`，固定到上游提交。
- P0 分支：`fix/p0-evaluation`。
- 不移动原有 main、不重写提交、不覆盖历史权重和数据。
- 本轮仅在本地提交；发布分支或合入 main 是独立操作。

P0 中“显式评估选择、防覆盖、最终更新后验证”已由上游实现，本轮保留并验证。
新增分析输出隔离、参数与策略自适应、来源快照、预检和版本文档。

## 每次改进的工作方式

```bash
git status --short
git switch main
git pull --ff-only
git switch -c experiment/wind-curriculum-v1
# 修改、运行测试，然后只提交相关文件
git add lunarlander tests development
git commit -m "feat: add wind curriculum training"
git status --porcelain
git rev-parse HEAD
```

工作区干净后启动正式实验。实验名表达研究配置和版本，如
`artifacts/wind_curriculum_v1`；训练种子、验证种子、最终测试种子分别记录。
改变配置或重新运行时使用新目录，不给旧目录加覆盖开关。

每个实验至少保存：协议/配置、代码 commit、依赖版本、模型哈希、验证选择记录、
逐回合评估与完成标志。新评估和分析还保存准确源码快照；`git_dirty=true` 表示仅靠
commit 不能复原执行代码，需结合快照。快照不包含完整虚拟环境；仍需安装记录的依赖。
分析的 `inputs.json` 标识所用数据，即使移动目录仍可按哈希核对。

先跑开发种子做流程检查；最终测试集只在方案固定后使用。验证结束时记录的
`n_updates` 应包括最后一次参数更新；保留验证最优模型和终点模型。

## 标签与结果

```bash
# 在确认过的干净提交打标签，标签发布后不挪动
git tag -a p0-v1 -m "Validated P0 evaluation workflow"
# 核对本次改进没有改变历史实验
git diff --exit-code baseline/pre-p0-20261129 -- artifacts
python -m scripts.check_integrity --artifacts-only
```

`artifacts/checks/SHA256SUMS.txt` 是历史交付清单，不为消除新版源码差异而改写它。
`--artifacts-only` 校验清单中的实验文件；默认完整检查应在对应基线版本运行。
新输出若要长期保留，先明确选取协议、权重和完整数据，再提交；不要把开发缓存、
虚拟环境和临时测试结果混入代码提交。仓库目前跟踪已有权重和视频；将来大文件
明显增多时再统一规划 Git LFS，避免在本轮迁移历史数据。

## 发布与回看

检查通过后，可发布独立分支供审阅：

```bash
git push -u origin fix/p0-evaluation
git push origin baseline/pre-p0-20261129
```

审阅后再合入 main。查看旧版本使用 `git show TAG:path` 或在另一个目录检出标签，
不要在有未提交改动的工作区执行 reset。已发布的错误通过 `git revert COMMIT` 撤销，
保留历史与对应实验记录。
