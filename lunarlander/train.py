"""PPO training with disjoint validation seeds and auditable checkpoints."""
import argparse
import json
import time
import platform
import importlib.metadata
import hashlib
from pathlib import Path
from functools import partial
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from .common import ENV_ID, episode, save_csv,make_env
from .contact_env import ENVIRONMENT_IDS,ENVIRONMENT_VERSIONS,ALIGNED_ENVIRONMENTS,DEFAULT_ENVIRONMENT,contact_parameters
from .paths import RUNS_DIR
from .provenance import record_provenance
from .measurement import measured_episode
from .rewards import ATTITUDE_CONFIG, LATERAL_CONFIG, OUTWARD_CONFIG, REWARD_VERSIONS, GOAL_REWARD, make_training_env
from .stratified import selection_key
from .wind_focus import WIND_DISTRIBUTIONS, distribution_config
from .hover import GROUPS as HOVER_GROUPS, HoverWindow
from .descent import DESCENT_CONFIG

class Validation(BaseCallback):
    def __init__(self, folder, every=65536, scenarios=('nominal',), seed_start=10000, episodes=10,
                 environment_version='legacy-v3', selection='return', hover_window=False, evaluation_factory=None):
        super().__init__()
        self.folder, self.every, self.next_eval = folder, every, every
        self.history, self.best, self.started = [], None, time.time()
        self.scenarios, self.seed_start, self.episodes = scenarios, seed_start, episodes
        self.environment_version=environment_version
        self.selection=selection
        self.evaluation_factory=evaluation_factory
        self.hover_window=hover_window

    def evaluate(self):
        values=[]
        for scenario in self.scenarios:
            env=(self.evaluation_factory(scenario) if self.evaluation_factory else
                 make_env(scenario,environment_version=self.environment_version))
            if self.hover_window:
                env=HoverWindow(env)
            try:
                values.extend(measured_episode(self.model,seed,scenario,env=env)[0]
                    for seed in range(self.seed_start,self.seed_start+self.episodes))
            finally:
                env.close()
        mean = float(np.mean([x['total_return'] for x in values]))
        nominal=[x['physical_pad_success'] for x in values if x['scenario']=='nominal']
        wind=[x['physical_pad_success'] for x in values if x['scenario']!='nominal']
        nominal_rate=float(np.mean(nominal)) if nominal else None
        wind_rate=float(np.mean(wind)) if wind else None
        key=selection_key(nominal_rate,wind_rate,mean) if self.selection=='physical-pad' else (mean,)
        entry = dict(timesteps=self.num_timesteps, phase='post_update', n_updates=self.model._n_updates,
            mean_return=mean,
            std_return=float(np.std([x['total_return'] for x in values], ddof=1)),
            success_rate=float(np.mean([x['success'] for x in values])),
            pad_success_rate=float(np.mean([x['pad_success'] for x in values])),
            nominal_physical_pad=nominal_rate, wind_mean_physical_pad=wind_rate,
            selection_key=list(key), selection=self.selection,
            elapsed_seconds=time.time()-self.started)
        self.history.append(entry)
        save_csv(self.folder/'validation.csv', self.history)
        save_csv(self.folder/f'validation_{self.num_timesteps}_post_update.csv', values)
        if self.best is None or key > self.best:
            self.best = key
            self.model.save(self.folder/'best_model')
            (self.folder/'best_checkpoint.json').write_text(json.dumps(entry, indent=2), encoding='utf-8')
        print(json.dumps(entry), flush=True)

    def _on_rollout_start(self):
        # SB3 calls this after the previous rollout's optimizer updates.
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval = (self.num_timesteps // self.every + 1) * self.every

    def _on_training_end(self):
        # Includes the final optimizer update, even for a short smoke run.
        if not self.history or self.history[-1]['timesteps'] != self.num_timesteps:
            self.evaluate()

    def _on_step(self):
        return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=1048576)
    p.add_argument('--entropy', type=float, default=.01)
    p.add_argument('--name', default=None)
    p.add_argument('--domain', choices=['nominal','randomized'], default='nominal')
    p.add_argument('--wind-distribution',choices=WIND_DISTRIBUTIONS,default='uniform')
    p.add_argument('--environment-version',choices=ENVIRONMENT_VERSIONS,default=DEFAULT_ENVIRONMENT)
    p.add_argument('--reward-version',choices=REWARD_VERSIONS,default='goal-v1',
                   help='goal-v1 is the task-aligned baseline; original is a historical control')
    p.add_argument('--selection',choices=['physical-pad','return'],default='physical-pad')
    p.add_argument('--init-model', type=Path, help='Continue from these weights AND optimizer state')
    p.add_argument('--run-dir', type=Path, help='Explicit output directory; refuses existing config')
    p.add_argument('--validation-scenarios', nargs='+', default=['nominal','wind','wind_only_20'])
    p.add_argument('--validation-seed-start', type=int, default=10000)
    p.add_argument('--validation-episodes', type=int, default=10)
    p.add_argument('--validation-every', type=int, default=65536)
    a=p.parse_args()
    torch.set_num_threads(1)
    name=a.name or f'ppo_seed{a.seed}'
    if a.steps <= 0 or a.validation_episodes <= 0 or a.validation_every <= 0:
        p.error('Steps, validation episodes and interval must be positive')
    from .common import SCENARIOS
    if any(s not in SCENARIOS for s in a.validation_scenarios):
        p.error('Unknown validation scenario')
    if len(set(a.validation_scenarios)) != len(a.validation_scenarios):
        p.error('Validation scenarios must be unique')
    if a.reward_version!='original' and a.environment_version not in ALIGNED_ENVIRONMENTS:
        p.error('Aligned rewards require a corrected-contact environment; use --reward-version original for legacy runs')
    if a.domain!='randomized' and a.wind_distribution!='uniform':
        p.error('--wind-distribution requires --domain randomized')
    if a.selection=='physical-pad' and ('nominal' not in a.validation_scenarios or len(a.validation_scenarios)<2):
        p.error('physical-pad selection requires nominal plus at least one wind scenario')
    folder=a.run_dir or RUNS_DIR/name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'config.json').exists():
        raise FileExistsError(f'Run already exists: {folder}; choose a new --name.')
    provenance=record_provenance(folder)
    config=dict(seed=a.seed, requested_steps=a.steps, n_envs=16, n_steps=1024,
        batch_size=64, n_epochs=4, gamma=.999, gae_lambda=.98, learning_rate=.0003,
        clip_range=.2, ent_coef=a.entropy, vf_coef=.5, max_grad_norm=.5,
        policy='MlpPolicy', net_arch=dict(pi=[64,64], vf=[64,64]), activation='Tanh',
        env=ENVIRONMENT_IDS[a.environment_version],contact_parameters=contact_parameters(a.environment_version),
        environment_version=a.environment_version,device='cpu', domain=a.domain,
        reward_version=a.reward_version, terminal_reward=GOAL_REWARD if a.reward_version!='original' else None,
        outward_guidance=OUTWARD_CONFIG if a.reward_version=='outward-v1' else None,
        lateral_guidance=LATERAL_CONFIG if a.reward_version=='lateral-v1' else None,
        attitude_guidance=ATTITUDE_CONFIG if a.reward_version=='attitude-v1' else None,
        descent_guidance=DESCENT_CONFIG if a.reward_version in ('descent-v1', *HOVER_GROUPS) else None,
        evaluation_reward='original reward in the same environment; unshaped',
        randomization=distribution_config(a.wind_distribution) if a.domain=='randomized' else None,
        wind_distribution=a.wind_distribution if a.domain=='randomized' else None,
        initialization=None if a.init_model is None else dict(path=a.init_model.as_posix(),
            sha256=hashlib.sha256(a.init_model.read_bytes()).hexdigest(), retains_optimizer=True),
        validation_seeds=list(range(a.validation_seed_start,a.validation_seed_start+a.validation_episodes)),
        validation_scenarios=a.validation_scenarios, selection=a.selection,
        selection_rule=('nominal>=0.90: (1,wind_mean,nominal,original_return); otherwise (0,nominal,wind_mean,original_return); first wins ties'
                        if a.selection=='physical-pad' else 'maximum mean original return; first wins ties'),
        validation_phase='post_update', validation_every=a.validation_every,
        normalize_observations=False, normalize_rewards=False,
        platform=platform.platform(), python=platform.python_version(),
        versions={k:importlib.metadata.version(k) for k in ['torch','stable-baselines3','gymnasium','numpy','Box2D']})
    config['git_commit']=provenance['git_commit']
    config['git_dirty']=provenance['git_dirty']
    config['source_provenance']='provenance.json'
    config['source_sha256']={Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    from . import randomization, common,contact_env,rewards,landing,wind_focus,descent
    for module in (randomization, common,contact_env,rewards,landing,wind_focus,descent):
        source=Path(module.__file__)
        config['source_sha256'][source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    factory=partial(make_training_env,domain=a.domain,environment_version=a.environment_version,
                    reward_version=a.reward_version,wind_distribution=a.wind_distribution)
    info_keys=('original_episode_return','training_episode_return','reward_version')
    if a.domain=='randomized':
        info_keys+=('enable_wind','wind_power','turbulence_power','wind_band','hard_corner')
    env=make_vec_env(factory,
        n_envs=16,seed=a.seed,monitor_dir=str(folder/'monitor'),
        monitor_kwargs={'info_keywords':info_keys})
    if a.init_model:
        model=PPO.load(a.init_model,env=env,device='cpu',seed=a.seed,ent_coef=a.entropy)
        for key in ('n_steps','batch_size','n_epochs','gamma','gae_lambda','learning_rate','clip_range','ent_coef'):
            value=getattr(model,key)
            config[key]=float(value(1.0)) if callable(value) else value
        config['initial_model_timesteps']=model.num_timesteps
    else:
        model=PPO('MlpPolicy',env,seed=a.seed,device='cpu',verbose=0,n_steps=1024,
            batch_size=64,n_epochs=4,gamma=.999,gae_lambda=.98,learning_rate=.0003,
            clip_range=.2,ent_coef=a.entropy,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])))
        config['initial_model_timesteps']=0
    (folder/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    model.set_logger(configure(str(folder),['csv']))
    cb=Validation(folder,a.validation_every,a.validation_scenarios,a.validation_seed_start,a.validation_episodes,a.environment_version,a.selection,
                  hover_window=a.reward_version in HOVER_GROUPS)
    start=time.time()
    model.learn(total_timesteps=a.steps,callback=cb)
    model.save(folder/'final_model')
    if a.domain=='randomized':
        (folder/'wind_exposure.json').write_text(json.dumps(env.env_method('get_wind_exposure'),indent=2),encoding='utf-8')
    (folder/'completed.json').write_text(json.dumps(dict(actual_steps=model.num_timesteps,
        total_steps_including_initial=config['initial_model_timesteps']+model.num_timesteps,
        n_updates=model._n_updates,
        best_sha256=hashlib.sha256((folder/'best_model.zip').read_bytes()).hexdigest(),
        final_sha256=hashlib.sha256((folder/'final_model.zip').read_bytes()).hexdigest(),
        elapsed_seconds=time.time()-start),indent=2),encoding='utf-8')
    env.close()

if __name__=='__main__': main()
