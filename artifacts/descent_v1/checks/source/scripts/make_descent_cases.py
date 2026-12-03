"""Balanced post-test illustrations, explicitly selected by outcome."""
import argparse
from pathlib import Path
import pandas as pd
import torch
from stable_baselines3 import PPO
from lunarlander.paths import ROOT
from lunarlander.study_reward import read_json, write_json, sha
from lunarlander.demo import replay
from lunarlander.compare import compose
from lunarlander.provenance import record_provenance


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--study',type=Path,required=True)
    root=parser.parse_args().study.resolve(); output=root/'demos'/'examples'
    if output.exists(): raise FileExistsError(output)
    p=read_json(root/'protocol.json'); specs=read_json(root/'evaluation'/'frozen_models.json')
    seed=p['demos']['training_seed']; scene='wind'
    data=pd.read_csv(root/'evaluation'/'episodes.csv')
    data=data[(data.training_seed==seed)&(data.scenario==scene)]
    a=data[data.group=='baseline'].set_index('seed'); b=data[data.group=='guided'].set_index('seed')
    cases={}
    for name,mask in [('improved',(a.physical_pad_success==0)&(b.physical_pad_success==1)),
                      ('regressed',(a.physical_pad_success==1)&(b.physical_pad_success==0))]:
        matching=sorted(a.index[mask].tolist())
        if matching: cases[name]=int(matching[0])
    output.mkdir(parents=True)
    record_provenance(output,sources=[Path(__file__),ROOT/'lunarlander'/'demo.py',ROOT/'lunarlander'/'compare.py'])
    torch.set_num_threads(1); models={}
    for group in ('baseline','guided'):
        spec=specs[f'{group}_seed{seed}']; path=ROOT/spec['path']
        if sha(path)!=spec['sha256']: raise ValueError('Frozen model changed')
        models[group]=PPO.load(path,device='cpu')
    note='Post-test, outcome-selected illustrations: smallest episode seed for each direction, training seed 42, main wind. Not a random sample or aggregate performance evidence.'
    titles={'improved':'改善例：基线未成功，引导成功','regressed':'退步例：基线成功，引导未成功'}
    cards=[]
    for name,episode_seed in cases.items():
        folder=output/name; records=[]
        for group,label in [('baseline','基线 PPO'),('guided','稳定下降 PPO')]:
            result=replay(models[group],episode_seed,scene,folder,group,label,
                          environment_version=p['environment_version'],guidance=True)
            expected=(a if group=='baseline' else b).loc[episode_seed]
            if abs(result['total_return']-expected.total_return)>1e-8:
                raise ValueError('Video does not reproduce test episode')
            records.append(dict(group=group,**result))
        frames=compose(folder/'baseline.mp4',folder/'guided.mp4',folder/'comparison.mp4',titles[name])
        write_json(folder/'comparison.json',dict(selection_note=note,seed=episode_seed,training_seed=seed,
            scenario=scene,results=records,frames=frames,fps=25))
        cards.append(f'<h2>{titles[name]}（种子 {episode_seed}）</h2><video controls style="width:100%" src="{name}/comparison.mp4"></video>')
        print(name,episode_seed,[r['outcome'] for r in records],flush=True)
    write_json(output/'selection.json',dict(note=note,cases=cases))
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>改善与退步案例</title>
<body style="font-family:Arial,SimHei,sans-serif;max-width:1220px;margin:24px auto;color:black">
<h1>改善与退步案例</h1><p>这两例在测试后按结果挑选：固定训练种子 42，在主风场分别取改善和退步类别中编号最小的场景种子。用于解释行为差异，不能代替整体成功率。</p>
<p>两侧环境和场景种子相同；左右均独立使用 PPO，无动作接管。完整统计包括每组每场景 300 回合。</p>'''
    (output/'index.html').write_text(html+''.join(cards)+'</body></html>',encoding='utf-8')
    index=root/'demos'/'index.html'
    if index.exists():
        content=index.read_text(encoding='utf-8')
        content=content.replace('</body>','<p><a href="examples/index.html">另看：改善与退步案例（测试后按结果挑选）</a></p></body>')
        index.write_text(content,encoding='utf-8')


if __name__=='__main__': main()
