"""Render pre-specified demonstrations; never filter by success or test outcomes."""
import argparse
from pathlib import Path
import subprocess
import sys

from lunarlander.paths import ROOT
from lunarlander.provenance import record_provenance
from lunarlander.study_reward import read_json,sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,default=ROOT/'artifacts'/'wind_focus_v1')
    args = parser.parse_args(); root = args.study.resolve(); output = root/'demos'
    if output.exists(): raise FileExistsError(output)
    p = read_json(root/'protocol.json'); lock = read_json(root/'selection_lock.json'); demo = p['demos']
    models = [root/'runs'/f'{g}_seed{demo["training_seed"]}'/'best_model.zip' for g in ('uniform','focused')]
    for group,path in zip(('uniform','focused'),models):
        if sha(path)!=lock['models'][f'{group}_seed{demo["training_seed"]}']: raise ValueError('Demo model hash mismatch')
    output.mkdir()
    record_provenance(output,sources=[Path(__file__),ROOT/'lunarlander'/'compare.py',ROOT/'lunarlander'/'demo.py'])
    for scenario in demo['scenarios']:
        subprocess.run([sys.executable,'-m','lunarlander.compare','--left',str(models[0]),'--right',str(models[1]),
            '--left-label','均匀随机风训练','--right-label','中强风加权训练','--seed',str(demo['episode_seed']),'--scenario',scenario,
            '--environment-version','contact-v1','--output',str(output/scenario),'--title','同一初始条件下的风训练方案对比',
            '--selection-note',f'Training seed {demo["training_seed"]} and demo seed {demo["episode_seed"]} fixed before final test; no success filtering. Same original contact-v1 evaluation reward.'],cwd=ROOT,check=True)
    (output/'index.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>风训练对照</title><body style="font-family:Arial,SimHei,sans-serif;max-width:1200px;margin:24px auto;color:black">
<h1>均匀随机风与中强风加权训练</h1>
<p>固定训练种子 42、演示种子 81000，未按成败筛选。两组均使用 contact-v1 与 goal-v1 训练；视频分数为相同原始环境奖励口径。</p>
<h2>标准环境</h2><video controls style="width:100%" src="nominal/comparison.mp4"></video>
<h2>组合风 15/1.5</h2><video controls style="width:100%" src="wind/comparison.mp4"></video>
<h2>强组合风 20/2</h2><video controls style="width:100%" src="combined_20_2/comparison.mp4"></video>
<p>视频只解释策略行为，整体结论见独立测试结果。</p></body></html>''',encoding='utf-8')


if __name__=='__main__': main()
