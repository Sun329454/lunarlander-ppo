"""Replay the frozen, zero-extended descent policies before paired training."""
import pandas as pd
from stable_baselines3 import PPO
from .common import make_env
from .hover import HoverWindow
from .friction_diagnostics import contact_episode

def diagnose(root, initial):
    rows = []
    for training_seed, spec in initial.items():
        env = HoverWindow(make_env('combined_20_2', environment_version='friction-v1'))
        model = PPO.load(spec['path'], device='cpu')
        try:
            for seed in range(100000,100100):
                record = contact_episode(model,seed,'combined_20_2',env)
                rows.append(dict(training_seed=training_seed, seed=seed,
                                 first_contact=record['first_contact_step'],
                                 success=record['physical_pad_success'], **env.stats))
        finally:
            env.close()
        pd.DataFrame(rows).to_csv(root/'frozen_replay.csv',index=False)
        print(f'Replayed frozen descent seed {training_seed}',flush=True)
