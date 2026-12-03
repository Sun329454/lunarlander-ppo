"""Same frozen policy and episode seed, old versus high-friction environment."""
import argparse
from pathlib import Path
import torch
from stable_baselines3 import PPO

from lunarlander.paths import ROOT
from lunarlander.demo import replay
from lunarlander.compare import compose
from lunarlander.study_reward import read_json,write_json,sha
from lunarlander.common import make_env
from lunarlander.friction_diagnostics import contact_episode
from lunarlander.provenance import record_provenance


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,default=ROOT/'artifacts'/'friction_v1')
    args=p.parse_args();root=args.study.resolve();output=root/'demos'
    if output.exists():raise FileExistsError(output)
    protocol=read_json(root/'protocol.json');demo=protocol['demos'];spec=protocol['models'][str(demo['training_seed'])]
    path=ROOT/spec['path'];assert sha(path)==spec['sha256']
    torch.set_num_threads(1);policy=PPO.load(path,device='cpu')
    output.mkdir(); record_provenance(output,sources=[Path(__file__),ROOT/'lunarlander'/'demo.py',ROOT/'lunarlander'/'compare.py',ROOT/'lunarlander'/'friction_diagnostics.py'])
    for scenario in demo['scenarios']:
        folder=output/scenario;results=[]
        for version,label,stem in [('contact-v1','原摩擦','original'),('friction-v1','高摩擦','high')]:
            result=replay(policy,demo['episode_seed'],scenario,folder,stem,label,environment_version=version)
            env=make_env(scenario,environment_version=version)
            try:metrics=contact_episode(policy,demo['episode_seed'],scenario,env)
            finally:env.close()
            assert abs(result['total_return']-metrics['total_return'])<1e-9
            results.append(metrics)
        frames=compose(folder/'original.mp4',folder/'high.mp4',folder/'comparison.mp4','同一策略在原摩擦与高摩擦环境中的表现')
        write_json(folder/'comparison.json',dict(seed=demo['episode_seed'],model_sha256=spec['sha256'],results=results,frames=frames,fps=25))
    (output/'index.html').write_bytes('''<!doctype html><html lang="zh"><meta charset="utf-8"><title>高摩擦对照</title>
<body style="font-family:Arial,SimHei,sans-serif;max-width:1200px;margin:24px auto;color:black">
<h1>原摩擦与高摩擦</h1><p>左右使用同一个旧模型和相同场景种子 81000；仅接触摩擦不同，模型未重新训练。</p>
<h2>标准环境</h2><video controls style="width:100%" src="nominal/comparison.mp4"></video>
<h2>主风场</h2><video controls style="width:100%" src="wind/comparison.mp4"></video>
<h2>强组合风</h2><video controls style="width:100%" src="combined_20_2/comparison.mp4"></video>
<p>高摩擦抑制脚底滑动，仍保留旋转、翻倒和离地；完整统计见环境检查报告。</p></body></html>'''.encode('utf-8'))


if __name__=='__main__':main()
