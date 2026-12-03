"""Predeclared same-seed PPO comparisons with descent-reference telemetry."""
import argparse
from pathlib import Path
import torch
from stable_baselines3 import PPO
from lunarlander.paths import ROOT
from lunarlander.demo import replay
from lunarlander.compare import compose
from lunarlander.common import make_env
from lunarlander.friction_diagnostics import contact_episode
from lunarlander.study_descent import audit
from lunarlander.study_reward import read_json, write_json, sha
from lunarlander.provenance import record_provenance


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--study',type=Path,required=True)
    args=parser.parse_args(); root=args.study.resolve(); output=root/'demos'
    if output.exists(): raise FileExistsError(output)
    p=read_json(root/'protocol.json'); demo=p['demos']; checked=audit(root)
    torch.set_num_threads(1)
    specs={g:checked['models'][f'{g}_seed{demo["training_seed"]}'] for g in p['groups']}
    policies={g:PPO.load(ROOT/s['path'],device='cpu') for g,s in specs.items()}
    output.mkdir()
    record_provenance(output,sources=[Path(__file__),ROOT/'lunarlander'/'demo.py',ROOT/'lunarlander'/'compare.py',ROOT/'lunarlander'/'descent.py'])
    names={'nominal':'无风','wind':'主风场 15/1.5','combined_20_2':'强组合风 20/2'}
    for scene in demo['scenarios']:
        folder=output/scene; records=[]
        for group,label in [('baseline','基线 PPO'),('guided','稳定下降 PPO')]:
            result=replay(policies[group],demo['episode_seed'],scene,folder,group,label,
                environment_version=p['environment_version'],guidance=True)
            env=make_env(scene,environment_version=p['environment_version'])
            try: measured=contact_episode(policies[group],demo['episode_seed'],scene,env)
            finally: env.close()
            if result['total_return']!=measured['total_return']: raise ValueError('Rendered trajectory changed')
            records.append(dict(group=group,**measured))
        frames=compose(folder/'baseline.mp4',folder/'guided.mp4',folder/'comparison.mp4',names[scene]+'：基线与稳定下降引导')
        write_json(folder/'comparison.json',dict(seed=demo['episode_seed'],training_seed=demo['training_seed'],
            environment_version=p['environment_version'],frames=frames,fps=25,models=specs,results=records,
            selection='Predeclared seed 81000; no filtering by success',
            reference='Diagnostic reference for both policies, not an action override or measured internal policy phase',
            playback='Simultaneous t=0; completed side holds its last frame; no time warping'))
        print(scene,[(r['group'],r['physical_outcome']) for r in records],flush=True)
    for spec in specs.values():
        if sha(ROOT/spec['path'])!=spec['sha256']: raise ValueError('Model changed')
    (output/'index.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8"><title>稳定后下降：对照视频</title>
<body style="font-family:Arial,SimHei,sans-serif;max-width:1220px;margin:24px auto;color:black">
<h1>基线 PPO 与稳定下降 PPO</h1>
<p>左右均为高摩擦环境，使用相同初始模型继续训练、相同训练预算。固定训练种子 42、场景种子 81000，未按成败选片；单个视频不代表整体成功率。</p>
<p>reference 是根据位置和速度计算的参考状态，并非策略内部阶段。ALIGN 表示仍需纠偏，DESCEND 表示满足下降参考条件，CONTACT 表示接地。两侧都显示同一参考公式，只有右侧训练时使用引导奖励。</p>
<p>视频回报均为原始环境回报；训练奖励另行记录。左右同时开始，较早结束的一侧停留在最后一帧。</p>
<h2>主风场</h2><video controls style="width:100%" src="wind/comparison.mp4"></video>
<h2>强组合风</h2><video controls style="width:100%" src="combined_20_2/comparison.mp4"></video>
<h2>无风</h2><video controls style="width:100%" src="nominal/comparison.mp4"></video>
<p><a href="../evaluation/aggregate.csv">汇总数据</a> · <a href="../report.md">实验说明</a></p></body></html>''',encoding='utf-8')


if __name__=='__main__': main()
