"""Run the current controller, with stable-contact shutdown enabled by default.

The deployment choice is separate from the immutable experiment decision.
The default uses the exact tested settle configuration, without retraining.
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch

from .demo import frame_with_telemetry
from .landing import landing_state
from .landing_finish import FinishConfig
from .paths import ROOT
from .study_full_pipeline import read, write, sha, runtime
from .study_full_recheck import replay
from .study_control_benchmark import verify, audit
from .study_probe import WINDOW_MASK


PROFILE = ROOT / 'configs/current_controller.json'


def load_profile(path=PROFILE, *, no_settle=False):
    profile = read(path)
    benchmark = ROOT / profile['benchmark']
    base, controls = verify(benchmark)
    audit(benchmark)
    study = ROOT / base['study']
    if study.resolve() != (ROOT / profile['study']).resolve():
        raise ValueError('Controller and evidence refer to different training studies')
    expected = dict(lookahead=0., settle=True, **controls['finish'])
    if profile['default_arm'] != 'force_settle' or profile['finish'] != expected:
        raise ValueError('Current controller must use the exact tested settle configuration')
    arm = 'ema_force' if no_settle else profile['default_arm']
    spec = controls['controls'][arm]
    if spec['method'] != 'ema_force' or spec['lookahead'] != 0.:
        raise ValueError('Deployment must use force-only compensation without precontact prediction')
    config = FinishConfig(lookahead=spec['lookahead'], settle=spec['settle'], **controls['finish'])
    protocol = dict(models=base['training_seeds'], compensation=base['compensation'])
    return profile, protocol, study, arm, config


def run_episode(study, protocol, config, model, seed, grid, *, output=None, video=False):
    """Execute the deployed controller; rendering is optional and observational."""
    folder = Path(output) if output is not None else None
    if video and folder is None:
        raise ValueError('Video recording needs an output folder')
    env, policy, calibration = runtime(study, 'full', model, grid,
                                       render_mode='rgb_array' if video else None)
    original_step = env.step
    executed = [0]

    def traced_step(action):
        before = env.obs()
        executed[0] = (env.prefix(before[:10]) if env.phase == 0 else
                       env.window(before * WINDOW_MASK) if env.phase == 1 else action)
        return original_step(action)

    env.step = traced_step
    writer = None
    rows, total = [], 0.
    label = '在线补偿 + 接地停火' if config.settle else '在线补偿：收尾关闭'

    def on_step(environment, observation, step, action, reward, terminated, truncated):
        nonlocal total
        total += reward
        row = dict(step=step, action=int(executed[0]), cumulative_return=total)
        row.update(zip(('x', 'y', 'vx', 'vy', 'angle', 'angular_velocity',
                        'left_contact', 'right_contact'), map(float, observation[:8])))
        rows.append(row)
        if writer and (step % 2 == 0 or terminated or truncated):
            state = landing_state(environment.unwrapped, observation, terminated, truncated)
            outcome = ('SUCCESS' if state['physical_pad_success'] else
                       'TIMEOUT' if truncated and not terminated else 'FAILURE') if terminated or truncated else None
            frame = frame_with_telemetry(environment, row, label, f'W={grid[0]},T={grid[1]}', seed, outcome)
            writer.append_data(np.asarray(frame))
            if terminated or truncated:
                frame.save(folder / 'final.png')
                for _ in range(25):
                    writer.append_data(np.asarray(frame))

    try:
        if video:
            writer = imageio.get_writer(str(folder / 'replay.mp4'), fps=25,
                                        codec='libx264', macro_block_size=1)
        result = replay(env, policy, calibration, protocol['compensation'], config, seed,
                        on_step=on_step if folder else None)
    finally:
        if writer:
            writer.close()
        env.close()
    if folder:
        pd.DataFrame(rows).to_csv(folder / 'trace.csv', index=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--model', type=int, help='Independent training seed; defaults to 201')
    parser.add_argument('--seed', type=int, default=840000, help='Environment seed')
    parser.add_argument('--wind', type=float, default=0.)
    parser.add_argument('--turbulence', type=float, default=0.)
    parser.add_argument('--no-settle', action='store_true', help='Explicitly disable shutdown for a paired control')
    parser.add_argument('--video', action='store_true', help='Also save an original-speed MP4')
    args = parser.parse_args(argv)
    if args.seed < 0 or not 0 <= args.wind <= 20 or not 0 <= args.turbulence <= 2:
        parser.error('Require nonnegative seed, wind in [0,20], turbulence in [0,2]')
    torch.set_num_threads(1)
    profile, protocol, study, arm, config = load_profile(no_settle=args.no_settle)
    model = args.model if args.model is not None else profile['default_model']
    if model not in protocol['models']:
        parser.error(f'Model must be one of {protocol["models"]}')
    args.output.mkdir(parents=True, exist_ok=False)
    grid = (args.wind, args.turbulence)
    result = run_episode(study, protocol, config, model, args.seed, grid,
                         output=args.output, video=args.video)
    if args.video:
        headless = run_episode(study, protocol, config, model, args.seed, grid)
        if result != headless:
            raise ValueError('Rendering changed the recorded episode')
    evidence = pd.read_csv(ROOT / profile['benchmark'] / 'test.csv')
    matched = evidence[(evidence.model == model) & (evidence.arm == arm) &
                       (evidence.seed == args.seed) & (evidence.wind == grid[0]) & (evidence.turb == grid[1])]
    if len(matched) == 1:
        for name in ('success', 'timeout', 'steps', 'fuel', 'settle_steps', 'gate_entries', 'gate_releases'):
            if not np.isclose(result[name], matched.iloc[0][name], atol=1e-9, rtol=0):
                raise ValueError(f'Deployed controller differs from frozen test: {name}')
    record = dict(profile_version=profile['version'], profile_sha256=sha(PROFILE),
                  model=model, seed=args.seed, wind=grid[0], turbulence=grid[1], arm=arm,
                  shutdown_enabled=config.settle, finish=config.to_dict(), result=result,
                  rendered_matches_headless=True if args.video else None,
                  matches_locked_test=True if len(matched) == 1 else None)
    write(args.output / 'result.json', record)
    print(record)


if __name__ == '__main__':
    main()
