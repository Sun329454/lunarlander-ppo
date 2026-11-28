"""PPO training with disjoint validation seeds and auditable checkpoints."""
import argparse
import json
import time
import platform
import importlib.metadata
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from .common import ENV_ID, episode, save_csv
from .paths import RUNS_DIR

class Validation(BaseCallback):
    def __init__(self, folder, every=65536):
        super().__init__()
        self.folder, self.every, self.next_eval = folder, every, every
        self.history, self.best, self.started = [], -float('inf'), time.time()

    def evaluate(self):
        values = [episode(self.model, seed)[0] for seed in range(10000, 10010)]
        mean = float(np.mean([x['total_return'] for x in values]))
        entry = dict(timesteps=self.num_timesteps, mean_return=mean,
            std_return=float(np.std([x['total_return'] for x in values], ddof=1)),
            success_rate=float(np.mean([x['success'] for x in values])),
            elapsed_seconds=time.time()-self.started)
        self.history.append(entry)
        save_csv(self.folder/'validation.csv', self.history)
        save_csv(self.folder/f'validation_{self.num_timesteps}.csv', values)
        if mean > self.best:
            self.best = mean
            self.model.save(self.folder/'best_model')
            (self.folder/'best_checkpoint.json').write_text(json.dumps(entry, indent=2), encoding='utf-8')
        print(json.dumps(entry), flush=True)

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval += self.every
        return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=1048576)
    p.add_argument('--entropy', type=float, default=.01)
    p.add_argument('--name', default=None)
    a=p.parse_args()
    torch.set_num_threads(1)
    name=a.name or f'ppo_seed{a.seed}'
    folder=RUNS_DIR/name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'config.json').exists():
        raise FileExistsError(f'Run already exists: {folder}; choose a new --name.')
    config=dict(seed=a.seed, requested_steps=a.steps, n_envs=16, n_steps=1024,
        batch_size=64, n_epochs=4, gamma=.999, gae_lambda=.98, learning_rate=.0003,
        clip_range=.2, ent_coef=a.entropy, vf_coef=.5, max_grad_norm=.5,
        policy='MlpPolicy', net_arch=dict(pi=[64,64], vf=[64,64]), activation='Tanh',
        env=ENV_ID, device='cpu', validation_seeds=list(range(10000,10010)),
        validation_every=65536, normalize_observations=False, normalize_rewards=False,
        platform=platform.platform(), python=platform.python_version(),
        versions={k:importlib.metadata.version(k) for k in ['torch','stable-baselines3','gymnasium','numpy','Box2D']})
    (folder/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    env=make_vec_env(ENV_ID,n_envs=16,seed=a.seed,monitor_dir=str(folder/'monitor'))
    model=PPO('MlpPolicy',env,seed=a.seed,device='cpu',verbose=0,n_steps=1024,
        batch_size=64,n_epochs=4,gamma=.999,gae_lambda=.98,learning_rate=.0003,
        clip_range=.2,ent_coef=a.entropy,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])))
    model.set_logger(configure(str(folder),['csv']))
    cb=Validation(folder)
    start=time.time()
    model.learn(total_timesteps=a.steps,callback=cb)
    model.save(folder/'final_model')
    (folder/'completed.json').write_text(json.dumps(dict(actual_steps=model.num_timesteps,
        elapsed_seconds=time.time()-start),indent=2),encoding='utf-8')
    env.close()

if __name__=='__main__': main()
