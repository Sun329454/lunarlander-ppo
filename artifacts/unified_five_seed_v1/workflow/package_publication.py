"""Package immutable experiment evidence and readable summaries for Git."""
from pathlib import Path
import gzip,hashlib,json,shutil,tarfile
import pandas as pd
root=Path(__file__).resolve().parent;formal=root/'formal';dest=root/'publication';dest.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((formal/'source_lock.json').read_text())
assert lock['protocol_sha256']==sha(formal/'protocol.json')
for n,h in lock['files'].items():assert sha(root/'source'/n)==h,n
for name,record in [('episodes.csv','evaluation_completed.json'),('controls/test.csv','controls/test_completed.json')]:
 d=json.loads((formal/record).read_text());assert sha(formal/name)==d['sha256'],name
for name in ['protocol.json','source_lock.json','environment.json','training_audit.json','inference_audit.json','evaluation_completed.json','summary.csv','paired_comparisons.csv','front_versions_report.md','front_versions_summary.csv','version_wind_grid.csv']:
 shutil.copy2(formal/name,dest/name)
(dest/'controls').mkdir(exist_ok=True)
for name in ['protocol.json','protocol_lock.json','control_protocol.json','selected_gain.json','validation_completed.json','test_completed.json','report_completed.json','summary.csv','comparisons.csv']:
 shutil.copy2(formal/'controls'/name,dest/'controls'/name)
for name in ['episodes.csv','controls/test.csv','controls/validation.csv']:
 f=dest/(name+'.gz');f.parent.mkdir(exist_ok=True)
 with f.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as out,(formal/name).open('rb') as src:shutil.copyfileobj(src,out)
 with gzip.open(f,'rb') as src:assert hashlib.sha256(src.read()).hexdigest()==sha(formal/name)
files=sorted(p for p in formal.rglob('*') if p.is_file())
manifest=[dict(path=p.relative_to(formal).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
(dest/'record_manifest.json').write_text(json.dumps(manifest,indent=2))
archive=dest/'complete_training_records.tar.gz'
with archive.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as zipped,tarfile.open(fileobj=zipped,mode='w|') as tar:
 for p in files:tar.add(p,arcname='formal/'+p.relative_to(formal).as_posix(),recursive=False)
with tarfile.open(archive,'r:gz') as tar:
 members={m.name:m for m in tar.getmembers()}
 assert len(members)==len(manifest)
 for x in manifest:
  with tar.extractfile(members['formal/'+x['path']]) as f:assert hashlib.sha256(f.read()).hexdigest()==x['sha256'],x['path']
# Additional readable grids and model-level results from the locked final data.
df=pd.read_csv(formal/'controls/test.csv')
df.groupby(['model','arm']).agg(success_rate=('success','mean'),n=('success','size'),timeout=('timeout','mean'),fuel=('fuel','mean')).to_csv(dest/'controls/per_model.csv')
grid=df.groupby(['arm','wind','turb']).agg(success_rate=('success','mean'),n=('success','size')).reset_index();grid.to_csv(dest/'controls/grid.csv',index=False)
summary=pd.read_csv(formal/'controls/summary.csv');comparisons=pd.read_csv(formal/'controls/comparisons.csv')
names={'D0':'D0','ema_dual':'EMA 双通道','ema_force':'仅横向力','force_settle':'横向力＋接地停火','force_predict':'横向力＋预判','force_combined':'横向力＋预判＋停火','nf_composite':'Neural-Fly 复合','nf_prediction':'Neural-Fly 预测','nf_constant':'常数基补偿','nf_settle':'Neural-Fly 复合＋停火','none_settle':'D0＋停火'}
lines=['# 五种子从零重训与统一评测','', '本轮于2026年12月14日完成，训练种子201–205。每种子30个节点，四组完全相同配置共享结果，实际130次训练，共74,711,040步。逐版本正式评测427,500回合，在线控制正式评测82,500回合，另有4,500回合控制增益验证。两类正式评测独立计算。','', '前段模型从本轮对应父模型分支训练，未使用历史权重。各项改动设置同父模型、同追加步数的直接对照。D0窗口与后段各262,144步，其单网络对照追加524,288步。所有节点采用固定最终检查点。','', '[全部前段版本与18项配对比较](front_versions_report.md) · [训练协议](protocol.json) · [训练审计](training_audit.json) · [推理审计](inference_audit.json)','', '## 在线控制结果','', '以下各行均为同一批新D0模型，friction-v1，15种风况等权，每方案7,500回合。强组合风一列每方案500回合。','', '| 方案 | 平均停稳率 | 强组合20/2 | 超时率 |','|---|---:|---:|---:|']
for _,x in summary.iterrows():
 strong=grid[(grid.arm==x.arm)&(grid.wind==20)&(grid.turb==2)].success_rate.iloc[0]
 lines.append(f'| {names[x.arm]} | {x.success_rate*100:.2f}% | {strong*100:.2f}% | {x.timeout*100:.2f}% |')
lines+=['','| 候选相对对照 | 差值pp | 区间等级 | 配对区间pp | 改善模型 |','|---|---:|---:|---:|---:|']
for _,x in comparisons.iterrows():lines.append(f'| {names[x.candidate]} 对 {names[x.baseline]} | {x.delta_pp:+.2f} | {x.ci_level*100:.2f}% | [{x.lower:+.2f}, {x.upper:+.2f}] | {x.positive_models}/5 |')
lines+=['','最终组合比D0平均提高5.64个百分点，探索性95%区间为[+2.69,+9.16]。接地停火独立增量为+0.55个百分点，校正区间下界为0，独立收益仍不确定。前段18项比较在各测试物理条件内使用Bonferroni校正的99.7222%区间，四项预设控制比较为98.75%，最终组合对D0为探索性95%。均采用20,000次模型与环境种子交叉配对bootstrap，保留风况整组。共享Neural-Fly表征未重复拟合带来的不确定性不在区间内。','', '## 完整记录与复核','', f'完整记录归档[complete_training_records.tar.gz](complete_training_records.tar.gz)包含formal目录全部{len(files):,}个文件，含150条节点记录、所有模型权重、优化器状态、训练进度、各环境monitor、标定与表征数据、所有分块及合并评测。原始文件逐一核对SHA-256，见[record_manifest.json](record_manifest.json)。未收入开发缓存和失败的小规模验证目录。','', '[逐版本回合CSV.gz](episodes.csv.gz) · [在线控制回合CSV.gz](controls/test.csv.gz) · [控制验证CSV.gz](controls/validation.csv.gz) · [运行主日志](formal.log) · [监督退出状态](run_status.json)','', 'CSV使用无损gzip压缩。pandas.read_csv可直接读取.csv.gz文件。SHA256SUMS核验发布文件，record_manifest.json核验解压后的原始文件。gzip解压后评测CSV哈希必须与evaluation_completed.json、controls/test_completed.json一致。','', '```python','import pandas as pd','df = pd.read_csv("artifacts/unified_five_seed_v1/episodes.csv.gz")','main = df[df.physics == "friction-v1"]','print(main.groupby("version").success.mean())','```','', '原始协议保留了运行机器的绝对路径，作为不可修改的历史记录。现有结果可直接读取与核验；重新训练会在新输出目录生成相应路径，使用仓库根目录中的统一入口。','', '```sh','python -m lunarlander.study_unified all --output artifacts/unified_five_seed_reproduction --workers 3','```','', '## 验证与限制','', '完整功能验证跑通训练、输入扩维、标定、表征拟合、控制验证与11方案评测。120项测试通过，正式模型在验证轨迹的102,866次决策均与PyTorch动作一致。运行时出现NumPy矩阵乘法警告，警告与每模型计数均保留。非有限输入、隐藏状态和输出会停止推理，本轮未触发。','', '本轮固定最终检查点，部分历史实验按验证选择最佳模型，因此新旧批次分别报告。主表测试物理统一为高摩擦。接触修复、摩擦变化的结果需结合训练与测试条件解释。测试种子只固定初始条件，不保证不同动作路径使用完全相同的后续随机噪声。模型只有五个，不能将回合数视作独立训练样本数。']
(dest/'README.md').write_text('\n'.join(lines)+'\n')
for name in ['formal.log','run_status.json','tests-final-v2.log','README.md']:
 if name=='README.md':continue
 shutil.copy2(root/name,dest/name)
(dest/'workflow').mkdir(exist_ok=True)
for name in ['run_experiment.py','status.py','package_publication.py']:
 shutil.copy2(root/name,dest/'workflow'/name)
# The launcher/status scripts are preserved as execution records; repository CLI above is the portable entry point.
(dest/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(dest).as_posix()}\n' for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'))
print(json.dumps(dict(files=len(files),archive_bytes=archive.stat().st_size,publication_bytes=sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()))))
