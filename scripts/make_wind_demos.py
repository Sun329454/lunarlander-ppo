"""Create transparent illustrative cases, separate from the held-out test set."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
from stable_baselines3 import PPO
from lunarlander.common import episode, save_csv,make_env,resolve_environment_version
from lunarlander.paths import ROOT, ARTIFACTS_DIR


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,default=ARTIFACTS_DIR/'wind_study_v1')
    args=parser.parse_args()
    study=args.study.resolve()
    environment_version=resolve_environment_version(json.loads((study/'protocol.json').read_text()))
    destination=study/'demos'
    if destination.exists(): raise FileExistsError(destination)
    torch.set_num_threads(1)
    paths={g:study/'runs'/f'{g}_seed42'/'best_model.zip' for g in ('control','dr')}
    models={g:PPO.load(p,device='cpu') for g,p in paths.items()}
    candidates=[]
    for seed in range(30000,30020):
        for group in ('control','dr'):
            env=make_env('wind',environment_version=environment_version)
            try:
                row,_=episode(models[group],seed,'wind',env=env)
            finally:
                env.close()
            candidates.append(dict(group=group,**row))
    comparison={seed:{r['group']:r for r in candidates if r['seed']==seed} for seed in range(30000,30020)}
    improvements=[seed for seed,rows in comparison.items() if rows['dr']['pad_success'] and not rows['control']['pad_success']]
    failures=[seed for seed,rows in comparison.items() if not rows['dr']['pad_success']]
    selections=[dict(name='nominal_fixed',seed=30000,scenario='nominal',title='标准环境：相同初始条件的着陆对比',
                     note='Fixed seed 30000, fixed training seed 42; not chosen for favorable results.')]
    if improvements:
        selections.append(dict(name='wind_improvement',seed=min(improvements),scenario='wind',title='风扰动案例：随机风训练改善目标区着陆',
                               note='First seed in 30000..30019 where DR reaches the target and control does not. Illustrative selection, not unbiased performance evidence.'))
    else:
        selections.append(dict(name='wind_fixed',seed=30000,scenario='wind',title='风扰动：相同初始条件的策略对比',
                               note='No DR-only target success in the 20 demo seeds; use fixed seed 30000.'))
    if failures:
        selections.append(dict(name='wind_remaining_failure',seed=min(failures),scenario='wind',title='剩余局限：随机风策略仍会失败',
                               note='First seed in 30000..30019 where DR does not reach the target. Includes off-pad resting, collision, bounds or timeout.'))
    destination.mkdir()
    save_csv(destination/'candidate_episodes.csv',candidates)
    (destination/'selection.json').write_text(json.dumps(dict(training_seed=42,
        candidate_seeds=list(range(30000,30020)),cases=selections,
        purpose='Illustrative successes and limitations; aggregate claims use independent 40000..40099 tests.'),
        indent=2,ensure_ascii=False),encoding='utf-8')
    for case in selections:
        subprocess.run([sys.executable,'-m','lunarlander.compare','--left',str(paths['control']),
                        '--right',str(paths['dr']),'--seed',str(case['seed']),'--scenario',case['scenario'],
                        '--output',str(destination/case['name']),'--title',case['title'],
                        '--selection-note',case['note'],'--environment-version',environment_version],cwd=ROOT,check=True)
    sections=[]
    for case in selections:
        name=case['name']
        sections.append(f'<section><h2>{case["title"]}</h2><p>环境种子：{case["seed"]}；两侧模型训练种子均为 42。</p>'
                        f'<video controls preload="metadata" src="{name}/comparison.mp4"></video></section>')
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PPO 风扰动对照演示</title>'
    html+='<style>body{font-family:Arial,"SimHei",sans-serif;color:black;max-width:1200px;margin:32px auto;padding:0 20px}video{width:100%}section{margin:36px 0}</style>'
    html+='<h1>PPO 风扰动对照演示</h1><p>左侧为标准环境继续训练，右侧为随机风继续训练。两侧初始种子相同，先结束的一侧保持最终画面。</p>'
    html+='<p>案例包含按明确规则选择的改善与失败过程，用于解释行为；整体性能请查看独立测试结果，不能用短视频代替统计结论。</p>'
    html+=''.join(sections)+'</html>'
    (destination/'index.html').write_text(html,encoding='utf-8')


if __name__=='__main__': main()
