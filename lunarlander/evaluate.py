"""Held-out evaluation. Never use these results to choose a training checkpoint."""
import argparse
import json
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor
from stable_baselines3 import PPO
from .common import episode, save_csv
from .paths import RUNS_DIR, RESULTS_DIR

def summarize(rows):
    result=[]
    for policy in sorted({r['policy'] for r in rows}):
        for scenario in sorted({r['scenario'] for r in rows}):
            group=[r for r in rows if r['policy']==policy and r['scenario']==scenario]
            if not group: continue
            returns=np.array([r['total_return'] for r in group])
            n=len(group)
            # Wilson interval for an episode-level binary outcome, not across-training uncertainty.
            rate=np.mean([r['success'] for r in group]); z=1.96
            center=(rate+z*z/(2*n))/(1+z*z/n)
            half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
            result.append(dict(policy=policy,scenario=scenario,n=n,mean_return=float(returns.mean()),
                std_return=float(returns.std(ddof=1)),median_return=float(np.median(returns)),
                min_return=float(returns.min()),success_rate=float(rate),success_ci_low=center-half,
                success_ci_high=center+half,**{key:float(np.mean([r[key] for r in group])) for key in
                ['pad_success','return_ge_200','length','crashed','out_of_bounds','timeout','main_steps','side_steps','fuel_penalty']}))
    return result

def evaluate_policy(task):
    name,episodes,seed_start=task
    torch.set_num_threads(1)
    policy=name if name in ('random','heuristic') else PPO.load(RUNS_DIR/name/'best_model.zip',device='cpu')
    rows=[]
    for scenario in ['nominal','wind','noise']:
        for seed in range(seed_start,seed_start+episodes):
            record,_=episode(policy,seed,scenario)
            rows.append(dict(policy=name,**record))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--seed-start',type=int,default=20000)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    torch.set_num_threads(1)
    policies=['random','heuristic']
    for folder in sorted((RUNS_DIR).glob('*')):
        if (folder/'completed.json').exists():
            policies.append(folder.name)
    rows=[]
    tasks=[(name,a.episodes,a.seed_start) for name in policies]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for batch in pool.map(evaluate_policy,tasks):
            rows.extend(batch)
            save_csv(RESULTS_DIR/'episodes.csv',rows)
            for item in summarize(batch): print(json.dumps(item),flush=True)
    summaries=summarize(rows)
    save_csv(RESULTS_DIR/'summary.csv',summaries)
    (RESULTS_DIR/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')

if __name__=='__main__': main()
