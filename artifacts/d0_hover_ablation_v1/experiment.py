"""Paired stage-05 reward ablation using the unified release's stage runners."""
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import subprocess

ROOT = Path(__file__).resolve().parent
SNAP = ROOT.parents[1]
sys.path.insert(0, str(SNAP))
from lunarlander import study_full_pipeline as pipeline
from lunarlander.study_probe import Probe, actor, load
from lunarlander.study_control_benchmark import replay
import pandas as pd
import torch

SOURCE = SNAP / 'artifacts/full_pipeline_v1'
PROTOCOL = pipeline.read(SOURCE / 'protocol.json')
ARMS = {'hover': 'hover-v1', 'normal': 'hover-control-v1'}
MODELS = list(range(201, 206))
GRID = list(product([0, 5, 10, 15, 20], [0, 1, 2]))
FIRST = 928000

def train(job):
    arm, seed = job
    torch.set_num_threads(1)
    out = ROOT / arm
    base = out / f'seed{seed}'
    transitions = base / 'transitions'
    transitions.mkdir(parents=True, exist_ok=True)
    saved = SOURCE / f'seed{seed}'
    manifest = pipeline.read(saved / 'transitions/hover_initial.json')
    initial = saved / 'transitions/hover_initial.zip'
    assert pipeline.sha(initial) == manifest['expanded_sha']
    assert pipeline.sha(saved / '04_descent/best_model.zip') == manifest['source_sha']
    for i in range(4, 8):
        spec = PROTOCOL['stages'][i]
        folder = base / spec['name']
        if (folder / 'completed.json').exists():
            assert pipeline.read(folder/'completed.json')['actual_steps'] == spec['steps']
            continue
        print('TRAIN', arm, seed, spec['name'], flush=True)
        if i == 4:
            cmd = [sys.executable,'-m','lunarlander.train','--seed',str(seed),'--steps','262144','--run-dir',str(folder),
                '--environment-version','friction-v1','--reward-version',ARMS[arm],'--domain','randomized',
                '--wind-distribution','focused-v1','--selection','physical-pad','--validation-scenarios','nominal','wind','combined_20_2',
                '--validation-seed-start','704000','--validation-episodes','25','--validation-every','131072','--init-model',str(initial)]
            with (base/'stage05.log').open('w') as log:
                subprocess.run(cmd,cwd=SNAP,check=True,stdout=log,stderr=subprocess.STDOUT)
        else:
            pipeline.prepare_transition(out,seed,i)
            folder.mkdir()
            pipeline.custom_stage(out,seed,i,spec,PROTOCOL,folder)
        completed = pipeline.read(folder/'completed.json')
        assert completed['actual_steps'] == spec['steps']
        assert pipeline.sha(folder/'final_model.zip') == completed['final_sha256']
        assert pipeline.sha(folder/'best_model.zip') == completed['best_sha256']

def evaluate(job):
    arm, seed, wind, turb = job
    torch.set_num_threads(1)
    folder = ROOT / 'evaluations'
    path = folder/f'{arm}_{seed}_{wind}_{turb}.csv'
    if path.exists(): return
    out = ROOT / arm
    prefix, window = pipeline.own_components(out,seed)
    policy = actor(load(pipeline.stage_model(out,seed,'08_landing')))
    env = Probe('D0',prefix,window,grid=(wind,turb))
    rows = []
    try:
        for episode in range(FIRST,FIRST+100):
            row = replay(env,policy,None,None,None,{}, {},episode)
            rows.append(dict(arm=arm,model=seed,wind=wind,turb=turb,seed=episode,**row))
    finally: env.close()
    pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'),index=False)
    path.with_suffix('.tmp').replace(path)

if __name__ == '__main__':
    os.chdir(SNAP)
    protocol = dict(source_commit='73448c10ba74f8be6dab69c1aafe408bfaa1eaa1',models=MODELS,
        arms=ARMS,grid=GRID,test_start=FIRST,test_count=100,primary='equal grid D0 physical pad success hover minus normal',
        stages='05 only changes velocity cost. 06 uniform, 07 mixed, 08 D0 common recipes, independently trained per branch.',
        per_stage_steps=262144,total_new_steps=10485760,seed_parents={s:pipeline.sha(SOURCE/f'seed{s}/transitions/hover_initial.zip') for s in MODELS})
    locked=ROOT/'protocol.json'
    if locked.exists(): assert json.loads(locked.read_text())==json.loads(json.dumps(protocol))
    else: locked.write_text(json.dumps(protocol,indent=2))
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(train,product(ARMS,MODELS)))
    (ROOT/'evaluations').mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(evaluate,[(a,s,w,t) for a,s,(w,t) in product(ARMS,MODELS,GRID)]))
    print('EVALUATION COMPLETE', flush=True)
