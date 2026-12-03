"""Fixed-seed reward comparison videos, independent of test-set performance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from lunarlander.paths import ROOT
from lunarlander.provenance import record_provenance


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,default=ROOT/'artifacts'/'reward_study_v1')
    args=parser.parse_args()
    root=args.study.resolve(); output=root/'demos'
    if output.exists(): raise FileExistsError(output)
    lock=json.loads((root/'selection_lock.json').read_text(encoding='utf-8'))
    models=[root/'runs'/f'{group}_seed42'/'best_model.zip' for group in ('original','goal')]
    for group,path in zip(('original','goal'),models):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=lock['models'][f'{group}_seed42']:
            raise ValueError('Demo model differs from the frozen model')
    output.mkdir()
    record_provenance(output,sources=[Path(__file__),ROOT/'lunarlander'/'compare.py',ROOT/'lunarlander'/'demo.py'])
    for scenario in ('nominal','wind'):
        subprocess.run([sys.executable,'-m','lunarlander.compare','--left',str(models[0]),'--right',str(models[1]),
            '--left-label','原奖励训练','--right-label','目标对齐奖励训练','--seed','80000','--scenario',scenario,
            '--environment-version','contact-v1','--output',str(output/scenario),
            '--title','同一初始条件下的奖励方案对比',
            '--selection-note','Training seed 42 and demo seed 80000 fixed before final test; no success filtering. Evaluation return is original contact-v1 reward.'],
            cwd=ROOT,check=True)
    (output/'index.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>目标奖励对照</title><body style="font-family:Arial,SimHei,sans-serif;max-width:1200px;margin:24px auto;color:black">
<h1>原奖励与目标对齐奖励</h1>
<p>固定训练种子 42、演示种子 80000，未按成功与否筛选。两侧均在 contact-v1 中运行；分数为相同原始奖励口径。</p>
<h2>标准环境</h2><video controls style="width:100%" src="nominal/comparison.mp4"></video>
<h2>组合风环境</h2><video controls style="width:100%" src="wind/comparison.mp4"></video>
<p>视频解释策略行为，整体结论见独立测试结果。</p></body></html>''',encoding='utf-8')


if __name__=='__main__': main()
