"""Summarize existing descent-study failures and replay paired examples."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from lunarlander.common import make_env
from lunarlander.compare import compose
from lunarlander.friction_diagnostics import contact_episode
from lunarlander.demo import replay
from lunarlander.paths import ROOT
from lunarlander.study_reward import read_json, sha, write_json

SCENE = 'combined_20_2'
PHASES = ['no_foot_contact', 'first_touch_outside', 'first_touch_inside']


def plot_pair(folder, records):
    fig, axes = plt.subplots(4, 2, sharex=True, figsize=(11, 8), layout='constrained')
    metrics = [('x', 'y'), ('vx', 'vy'), ('angle', 'angular_velocity'),
               ('action', 'left_contact', 'right_contact')]
    for column, (group, first_contact) in enumerate(records.items()):
        trace = pd.read_csv(folder / f'{group}_trace.csv')
        time = (trace['step'] - first_contact) / 50
        axes[0, column].set_title(group)
        for row, names in enumerate(metrics):
            for metric in names:
                axis = axes[row, column]
                axis.plot(time, trace[metric], label=metric,
                          drawstyle='steps-post' if row == 3 else 'default')
            axis.axvline(0, color='black', linewidth=0.8, linestyle='--')
            axis.set_xlim(-1.5, 2.)
            axis.grid(alpha=0.2)
            axis.legend(loc='upper right', fontsize=8)
        axes[-1, column].set_xlabel('Seconds relative to first physical foot contact')
    fig.savefig(folder / 'trajectory.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'artifacts/descent_v1/evaluation')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.source / 'episodes.csv')
    models = read_json(args.source / 'frozen_models.json')
    data['first_contact_region'] = np.select(
        [data.had_foot_contact.eq(0), data.first_touch_on_pad.eq(0)], PHASES[:2],
        default=PHASES[2])
    args.output.mkdir(parents=True, exist_ok=False)
    keys = ['scenario', 'group', 'first_contact_region']
    data.groupby(keys + ['physical_outcome']).size().rename('episodes').to_csv(args.output / 'outcomes.csv')
    data.groupby(keys + ['physical_pad_success'])[
        ['first_contact_abs_vx', 'first_contact_abs_vy', 'first_contact_abs_angle',
         'max_abs_angle_after_contact', 'liftoff_events', 'contact_slip_estimate_m']
    ].median().to_csv(args.output / 'medians.csv')
    strong = data[data.scenario.eq(SCENE)]
    old = strong[strong.group.eq('baseline')].set_index(['training_seed', 'seed'])
    new = strong[strong.group.eq('guided')].set_index(['training_seed', 'seed'])
    torch.set_num_threads(1)
    for region in PHASES[1:]:
        eligible = old.first_contact_region.eq(region) & old.physical_pad_success.eq(0)
        match = old[eligible & new.physical_pad_success.eq(1)].sort_index()
        policies = {}
        env = make_env(SCENE, environment_version='friction-v1')
        try:
            for train_seed, seed in match.index:
                train_seed, seed = int(train_seed), int(seed)
                measured = {}
                for group in ('baseline', 'guided'):
                    key = f'{group}_seed{train_seed}'
                    if key not in policies:
                        spec = models[key]
                        path = ROOT / spec['path']
                        if sha(path) != spec['sha256']:
                            raise ValueError(f'Model checksum mismatch: {path}')
                        policies[key] = PPO.load(path, device='cpu')
                    measured[group] = contact_episode(policies[key], seed, SCENE, env)
                first_region = int(region == 'first_touch_inside')
                if (measured['baseline']['first_contact_points_in_pad'] == first_region
                        and not measured['baseline']['physical_pad_success']
                        and measured['guided']['physical_pad_success']):
                    break
            else:
                raise ValueError(f'No replay retained both outcomes: {region}')
        finally:
            env.close()
        folder = args.output / region
        contacts = {}
        for group, expected in measured.items():
            result = replay(policies[f'{group}_seed{train_seed}'], seed, SCENE, folder, group,
                            group, environment_version='friction-v1')
            if (not np.isclose(result['total_return'], expected['total_return'], atol=1e-7, rtol=0)
                    or result['first_contact_step'] != expected['first_contact_step']
                    or result['length'] != expected['length']):
                raise ValueError('Rendered replay differs from local headless replay')
            contacts[group] = result['first_contact_step']
        plot_pair(folder, contacts)
        frames = compose(folder / 'baseline.mp4', folder / 'guided.mp4',
                         folder / 'comparison.mp4', f'Strong wind: {region}, seed {seed}')
        write_json(folder / 'case.json', dict(training_seed=train_seed, seed=seed, frames=frames,
            selection='First historical pair retaining the failure category and guided success on local replay',
            historical_outcomes={g: table.loc[(train_seed, seed), 'physical_outcome']
                                 for g, table in [('baseline', old), ('guided', new)]},
            episodes=measured))
        print(region, train_seed, seed, frames, flush=True)


if __name__ == '__main__':
    main()
