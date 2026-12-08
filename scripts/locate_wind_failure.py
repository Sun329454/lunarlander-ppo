"""Replay frozen baseline policies to compare approach and contact telemetry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from gymnasium.envs.box2d.lunar_lander import FPS, SCALE, VIEWPORT_W
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from lunarlander.common import make_env
from lunarlander.friction_diagnostics import contact_episode
from lunarlander.paths import ROOT
from lunarlander.study_reward import sha

SCENES = ('nominal', 'wind', 'combined_20_2')
HEIGHTS = (0.30, 0.15)
WINDOWS = (1., .5, .25)


def category(result):
    if result['first_contact_step'] is None:
        return 'no_foot_contact'
    location = 'inside' if result['first_contact_points_in_pad'] else 'outside'
    outcome = 'success' if result['physical_pad_success'] else 'failure'
    return f'{location}_{outcome}'


def replay_batch(task):
    spec, scene, historical = task
    torch.set_num_threads(1)
    path = ROOT / spec['path']
    if sha(path) != spec['sha256']:
        raise ValueError(f'Checkpoint checksum mismatch: {path}')
    policy = PPO.load(path, device='cpu')
    env = make_env(scene, environment_version='friction-v1')
    episodes, heights, aligned = [], [], []
    try:
        for old in historical:
            trace = []
            seed = int(old['seed'])
            result = contact_episode(policy, seed, scene, env, on_step=lambda _, row: trace.append(row))
            if (result['length'] != old['length'] or result['physical_outcome'] != old['physical_outcome']
                    or not np.isclose(result['total_return'], old['total_return'], atol=1e-7, rtol=0)
                    or result['first_contact_step'] != (
                        None if pd.isna(old['first_contact_step']) else old['first_contact_step'])):
                raise ValueError(f'Replay differs: {scene}, model {spec["training_seed"]}, episode {seed}')
            key = dict(scenario=scene, training_seed=spec['training_seed'], seed=seed, group=category(result))
            episode = {**key, **result}
            episodes.append(episode)
            touch = result['first_contact_step']
            if touch is None:
                continue
            raw = env.unwrapped
            half_screen = VIEWPORT_W / SCALE / 2
            center = (raw.helipad_x1 + raw.helipad_x2) / 2
            pad_half_width = (raw.helipad_x2 - raw.helipad_x1) / 2 / half_screen
            x_center = center / half_screen - 1.
            for row in trace:
                row['abs_x_error'] = abs(row['x'] - x_center)
                row['inward_vx'] = -np.sign(row['x'] - x_center) * row['vx']
                row['downward_vy'] = -row['vy']
                row['center_outside'] = int(row['abs_x_error'] > pad_half_width)
            before = trace[:touch-1]
            for height in HEIGHTS:
                crossing = next((after for previous, after in zip(before, before[1:])
                                 if previous['y'] > height >= after['y']), None)
                if crossing is not None:
                    heights.append({**key, 'height':height, **crossing,
                                    'seconds_to_contact':(touch-crossing['step']) / FPS})
            for window in WINDOWS:
                steps = round(window * FPS)
                if len(before) < steps:
                    continue
                row = before[-steps]
                label = f'last_{window:g}s'
                episode[f'{label}_start_abs_x_error'] = row['abs_x_error']
                episode[f'{label}_x_gain'] = row['abs_x_error'] - before[-1]['abs_x_error']
            for row in trace[max(0, touch - FPS - 1): touch + FPS // 2]:
                aligned.append({**key, **row, 'seconds_from_contact':(row['step']-touch) / FPS})
    finally:
        env.close()
    return episodes, heights, aligned


def summarize_approach(output, heights, aligned):
    """Compare both height crossings within each episode and plot contact-aligned curves."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    keys = ['scenario', 'group', 'training_seed', 'seed']
    high, low = HEIGHTS
    paired = heights[heights.height.eq(high)].merge(
        heights[heights.height.eq(low)], on=keys, suffixes=('_high', '_low'),
        validate='one_to_one')
    paired = paired.loc[paired.step_high.lt(paired.step_low)].copy()
    paired['x_gain'] = paired.abs_x_error_high - paired.abs_x_error_low
    paired['elapsed'] = (paired.step_low - paired.step_high) / FPS
    paired['grew'] = paired.x_gain.lt(0)
    paired['left_pad_range'] = paired.center_outside_high.eq(0) & paired.center_outside_low.eq(1)
    paired['entered_pad_range'] = paired.center_outside_high.eq(1) & paired.center_outside_low.eq(0)
    paired.groupby(keys[:-1]).agg(
        episodes=('seed', 'size'), outside_high=('center_outside_high', 'sum'),
        outside_low=('center_outside_low', 'sum'), left_pad_range=('left_pad_range', 'sum'),
        entered_pad_range=('entered_pad_range', 'sum'), error_grew=('grew', 'sum'),
        median_x_gain=('x_gain', 'median'), median_elapsed=('elapsed', 'median'),
    ).to_csv(output/'paired_heights.csv')

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(11, 7), layout='constrained')
    scene = aligned[aligned.scenario.eq('combined_20_2')]
    labels = {'inside_success': 'On-pad touch, landed', 'inside_failure': 'On-pad touch, failed',
              'outside_success': 'Off-pad touch, recovered', 'outside_failure': 'Off-pad touch, failed'}
    colors = {'inside_success': '#0072B2', 'inside_failure': '#CC79A7',
              'outside_success': '#009E73', 'outside_failure': '#D55E00'}
    metrics = {'abs_x_error': 'Horizontal error (normalized)', 'inward_vx': 'Velocity toward pad (normalized)',
               'downward_vy': 'Downward velocity (normalized)', 'angle': 'Absolute tilt (rad)'}
    window = scene.copy()
    window['angle'] = window.angle.abs()
    # A fixed cohort per curve prevents early termination from changing the pre-touch medians.
    starts = window[window.seconds_from_contact.eq(-1.)][keys]
    ends = window[window.seconds_from_contact.eq(0.)][keys]
    cohort = starts.merge(ends, on=keys, validate='one_to_one')
    window = window[window.seconds_from_contact.le(0.)].merge(cohort, on=keys)
    for ax, (metric, title) in zip(axes.flat, metrics.items()):
        for group, rows in window.groupby('group'):
            median = rows.groupby('seconds_from_contact')[metric].median()
            n = len(cohort[cohort.group.eq(group)])
            ax.plot(median.index, median, label=f'{labels[group]} (n={n})', color=colors[group])
        if metric == 'inward_vx':
            ax.axhline(0., color='black', linewidth=0.8, linestyle='--')
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel('Seconds relative to first foot contact')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Strong combined wind (20/2) | Median approach by outcome')
    fig.savefig(output/'approach_curves.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'artifacts/attitude_v1/evaluation')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    data_path = args.source / 'episodes.csv'
    data = pd.read_csv(data_path)
    models = json.loads((args.source / 'frozen_models.json').read_text())
    baseline = data.loc[data.group.eq('baseline') & data.scenario.isin(SCENES)]
    if baseline.duplicated(['scenario', 'training_seed', 'seed']).any():
        raise ValueError('Duplicate baseline episodes')
    tasks = [(models[f'baseline_seed{seed}'], scene, subset.to_dict('records'))
             for (scene, seed), subset in baseline.groupby(['scenario', 'training_seed'])]
    columns = [[], [], []]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(replay_batch, tasks):
            for destination, rows in zip(columns, batch):
                destination.extend(rows)
            print(f'Replayed {len(columns[0])}/{len(baseline)} episodes', flush=True)
    episodes, heights, aligned = map(pd.DataFrame, columns)
    args.output.mkdir(parents=True, exist_ok=False)
    keys = ['scenario', 'group', 'training_seed']
    episodes.to_csv(args.output/'episodes.csv', index=False)
    heights.to_csv(args.output/'height_crossings.csv', index=False)
    aligned.to_csv(args.output/'touch_aligned.csv.gz', index=False)
    episodes.groupby(keys).size().rename('episodes').to_csv(args.output/'counts.csv')
    metrics = ['abs_x_error', 'inward_vx', 'downward_vy', 'seconds_to_contact']
    grouped = heights.groupby(keys + ['height'])
    summary = grouped[metrics].median().join(grouped.size().rename('crossings'))
    summary['outside_count'] = grouped.center_outside.sum()
    summary.to_csv(args.output/'height_summary.csv')
    summarize_approach(args.output, heights, aligned)
    (args.output/'inputs.json').write_text(json.dumps({
        'source_episodes_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'replayed_episodes': len(episodes), 'height_levels': HEIGHTS,
        'verified_against_source': ['total_return', 'length', 'physical_outcome', 'first_contact_step'],
        'models': {key: spec for key, spec in models.items() if spec['group']=='baseline'},
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
