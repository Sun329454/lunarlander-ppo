"""Frozen paired P1-B training and one-shot version-2 physical-contact evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from .common import SCENARIOS,save_csv,make_env
from .evaluate import summarize,wilson
from .measurement import measured_episode
from .paths import ROOT,RUNS_DIR
from .provenance import record_provenance
from .stratified import make_uniform_env,make_stratified_env,selection_key
from .train import Validation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PhysicalValidation(Validation):
    def __init__(self,folder,seed_start,episodes):
        super().__init__(folder,65536,('nominal','wind','wind_only_20'),seed_start,episodes)
        self.best_key=None

    def evaluate(self):
        values=[]
        for scenario in self.scenarios:
            env=make_env(scenario)
            try:
                values.extend(measured_episode(self.model,seed,scenario,env=env)[0]
                    for seed in range(self.seed_start,self.seed_start+self.episodes))
            finally:
                env.close()
        nominal=float(np.mean([r['physical_pad_success'] for r in values if r['scenario']=='nominal']))
        wind=float(np.mean([r['physical_pad_success'] for r in values if r['scenario']!='nominal']))
        mean=float(np.mean([r['total_return'] for r in values]))
        key=selection_key(nominal,wind,mean)
        entry=dict(timesteps=self.num_timesteps,phase='post_update',n_updates=self.model._n_updates,
            nominal_physical_pad=nominal,wind_mean_physical_pad=wind,mean_return=mean,
            selection_key=list(key),qualified=bool(key[0]),elapsed_seconds=time.time()-self.started)
        self.history.append(entry)
        save_csv(self.folder/'validation.csv',self.history)
        save_csv(self.folder/f'validation_{self.num_timesteps}_post_update.csv',values)
        if self.best_key is None or key>self.best_key:
            self.best_key=key
            self.model.save(self.folder/'best_model')
            (self.folder/'best_checkpoint.json').write_text(json.dumps(entry,indent=2))
        print(json.dumps(entry),flush=True)


def train_one(task):
    root,spec,protocol=task
    folder=Path(root)/'runs'/spec['name']; folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    seed=spec['training_seed']; initial=ROOT/protocol['initialization'][str(seed)]['path']
    if sha(initial)!=protocol['initialization'][str(seed)]['sha256']:
        raise ValueError('Initialization changed')
    factory=make_uniform_env if spec['group']=='uniform' else make_stratified_env
    env=make_vec_env(factory,n_envs=16,seed=seed,monitor_dir=str(folder/'monitor'),
        monitor_kwargs={'info_keywords':('enable_wind','wind_power','turbulence_power','wind_category')})
    try:
        model=PPO.load(initial,env=env,device='cpu',seed=seed)
        inherited={}
        for key in ('n_steps','batch_size','n_epochs','gamma','gae_lambda','learning_rate','clip_range',
                    'ent_coef','vf_coef','max_grad_norm'):
            value=getattr(model,key)
            inherited[key]=float(value(1.0)) if callable(value) else value
        config=dict(training_seed=seed,group=spec['group'],requested_steps=protocol['additional_steps_per_run'],
            initial_model_timesteps=model.num_timesteps,initial_updates=model._n_updates,
            initialization_sha256=sha(initial),n_envs=16,algorithm=inherited,
            validation=protocol['validation'],policy_net_arch=model.policy.net_arch,
            study_protocol_sha256=sha(Path(root)/'protocol.json'),source_provenance='../../provenance.json')
        (folder/'config.json').write_text(json.dumps(config,indent=2))
        model.set_logger(configure(str(folder),['csv']))
        started=time.time()
        callback=PhysicalValidation(folder,protocol['validation']['seed_start'],protocol['validation']['episodes_per_scenario'])
        model.learn(total_timesteps=protocol['additional_steps_per_run'],callback=callback)
        model.save(folder/'final_model')
        assert model.num_timesteps==protocol['additional_steps_per_run']
        (folder/'completed.json').write_text(json.dumps(dict(actual_steps=model.num_timesteps,
            total_steps_including_initial=config['initial_model_timesteps']+model.num_timesteps,
            n_updates=model._n_updates,best_sha256=sha(folder/'best_model.zip'),
            final_sha256=sha(folder/'final_model.zip'),elapsed_seconds=time.time()-started),indent=2))
        return spec['name']
    finally:
        env.close()


def make_protocol(smoke):
    seeds=[42] if smoke else [42,43,44]
    policies=[dict(name=f'{group}_seed{seed}',group=group,kind='ppo',training_seed=seed,
                   model=f'runs/{group}_seed{seed}/best_model.zip')
              for seed in seeds for group in ('uniform','stratified')]
    initialization={str(seed):dict(path=(RUNS_DIR/f'ppo_seed{seed}'/'final_model.zip').relative_to(ROOT).as_posix(),
        sha256=sha(RUNS_DIR/f'ppo_seed{seed}'/'final_model.zip')) for seed in seeds}
    scenarios=['nominal','wind','wind_only_20'] if smoke else [s for s in SCENARIOS if s!='noise']
    return dict(version=1,smoke=smoke,design='paired training-distribution comparison; unchanged observations/reward/physics',
        train_seeds=seeds,initialization=initialization,additional_steps_per_run=16384 if smoke else 1048576,
        distributions=dict(uniform={'nominal':.25,'combined':.75},
                           stratified={key:.25 for key in ('nominal','pure_wind','pure_turbulence','combined')}),
        parameter_ranges=dict(wind=[0,20],turbulence=[0,2]),
        measurement='v2 physical_pad_success: natural stable + center in pad + both touching Box2D ground contacts; legacy pad_success retained',
        validation=dict(seed_start=90050 if smoke else 12000,episodes_per_scenario=2 if smoke else 50,
            scenarios=['nominal','wind','wind_only_20'],every=65536,phase='post_update',
            selection='qualified nominal>=0.90: (1,wind_mean,nominal,return); otherwise (0,nominal,wind_mean,return); first wins ties'),
        final_test=dict(seed_start=90100 if smoke else 60000,episodes=2 if smoke else 100,
                        scenarios={s:SCENARIOS[s] for s in scenarios}),
        primary='physical_pad_success in wind(15,1.5)',policies=policies,
        engineering_targets=dict(primary_improvement_pp=5,nominal_drop_limit_pp=3,positive_training_pairs_min=2))


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol=make_protocol(args.smoke)
    args.output.mkdir(parents=True,exist_ok=False)
    record_provenance(args.output)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    tasks=[(str(args.output.resolve()),spec,protocol) for spec in protocol['policies']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(train_one,tasks):
            print(f'Completed training: {name}',flush=True)
    (args.output/'training_completed.json').write_text(json.dumps(dict(runs=len(tasks),
        steps=len(tasks)*protocol['additional_steps_per_run'])))


def evaluate_one(task):
    spec,scenario,seeds=task
    torch.set_num_threads(1)
    model='heuristic' if spec['kind']=='heuristic' else PPO.load(spec['resolved_model'],device='cpu')
    env=make_env(scenario); rows=[]
    try:
        for seed in seeds:
            result,_=measured_episode(model,seed,scenario,env=env)
            rows.append(dict(policy=spec['name'],group=spec['group'],training_seed=spec['training_seed'],**result))
    finally:
        env.close()
    return rows


def evaluate(args):
    folder=args.study/'evaluation'
    if folder.exists():
        raise FileExistsError(folder)
    protocol=json.loads((args.study/'protocol.json').read_text())
    if not (args.study/'training_completed.json').exists():
        raise ValueError('All training must complete before final evaluation')
    policies=protocol['policies']
    for spec in policies:
        model=args.study/spec['model']
        spec['resolved_model']=str(model.resolve()); spec['model_sha256']=sha(model)
        completed=json.loads((model.parent/'completed.json').read_text())
        if completed['best_sha256']!=spec['model_sha256']:
            raise ValueError('Selected model changed after training')
    policies=policies+[dict(name='heuristic',group='heuristic',kind='heuristic',training_seed=None)]
    test=protocol['final_test']
    for scenario,settings in test['scenarios'].items():
        if settings!=SCENARIOS[scenario]:
            raise ValueError('Scenario drift')
    folder.mkdir(parents=True,exist_ok=False)
    record_provenance(folder)
    lock=dict(protocol_sha256=sha(args.study/'protocol.json'),
        policies=[{k:v for k,v in spec.items() if k!='resolved_model'} for spec in policies],
        final_test=test,selection_frozen_before_test=True)
    (folder/'selection_lock.json').write_text(json.dumps(lock,indent=2))
    seeds=list(range(test['seed_start'],test['seed_start']+test['episodes']))
    tasks=[(spec,scenario,seeds) for spec in policies for scenario in test['scenarios']]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(evaluate_one,tasks):
            rows.extend(batch); save_csv(folder/'episodes.csv',rows)
            print(json.dumps(dict(policy=batch[0]['policy'],scenario=batch[0]['scenario'],episodes=len(rows))),flush=True)
    summary=summarize(rows)
    for entry in summary:
        part=[r for r in rows if r['policy']==entry['policy'] and r['scenario']==entry['scenario']]
        for field in ('physical_pad_success','stable_center_outside','center_in_pad'):
            entry[field]=float(np.mean([r[field] for r in part]))
        n_success=sum(r['physical_pad_success'] for r in part)
        entry['physical_pad_ci_low'],entry['physical_pad_ci_high']=wilson(n_success,len(part))
    save_csv(folder/'summary.csv',summary)
    (folder/'completed.json').write_text(json.dumps(dict(episodes=len(rows),groups=len(tasks))))


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    training=sub.add_parser('train'); training.add_argument('--output',type=Path,required=True)
    training.add_argument('--smoke',action='store_true'); training.add_argument('--workers',type=int,default=3)
    evaluation=sub.add_parser('evaluate'); evaluation.add_argument('--study',type=Path,required=True)
    evaluation.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('workers must be positive')
    train(args) if args.command=='train' else evaluate(args)


if __name__=='__main__':
    main()
