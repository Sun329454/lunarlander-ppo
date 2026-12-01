"""Environment, policies and episode metrics shared by training, evaluation and demo."""
from pathlib import Path
import csv
import numpy as np
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import heuristic
from .contact_env import CONTACT_ENV_ID,ENVIRONMENT_VERSIONS

ENV_ID = 'LunarLander-v3'


def resolve_environment_version(protocol=None,requested=None):
    recorded=None if protocol is None else protocol.get('environment_version','legacy-v3')
    if protocol is not None and recorded not in ENVIRONMENT_VERSIONS:
        raise ValueError(f'Unknown environment version in protocol: {recorded}')
    if protocol is not None and 'environment_version' in protocol and requested and requested!=recorded:
        raise ValueError('Requested environment version conflicts with the saved protocol')
    version=requested or recorded or 'contact-v1'
    if version not in ENVIRONMENT_VERSIONS:
        raise ValueError(f'Unknown environment version: {version}')
    return version


SCENARIOS = {
    'nominal': {},
    'wind': {'enable_wind': True, 'wind_power': 15.0, 'turbulence_power': 1.5},
    'noise': {'observation_noise': 0.03},
}
for _wind in (5, 10, 15, 20):
    SCENARIOS[f'wind_only_{_wind}'] = dict(enable_wind=True, wind_power=float(_wind), turbulence_power=0.0)
for _turbulence in (0.5, 1.0, 1.5, 2.0):
    SCENARIOS[f'turbulence_only_{_turbulence:g}'] = dict(enable_wind=True, wind_power=0.0, turbulence_power=_turbulence)
SCENARIOS['combined_20_2'] = dict(enable_wind=True, wind_power=20.0, turbulence_power=2.0)

def make_env(scenario='nominal', render_mode=None, *, environment_version='legacy-v3'):
    if environment_version not in ENVIRONMENT_VERSIONS:
        raise ValueError(f'Unknown environment version: {environment_version}')
    kwargs = SCENARIOS[scenario].copy()
    kwargs.pop('observation_noise', None)
    identifier=CONTACT_ENV_ID if environment_version=='contact-v1' else ENV_ID
    return gym.make(identifier, continuous=False, render_mode=render_mode, **kwargs)

def decide(policy, env, obs, rng, noise=0.):
    # A state-independent policy must not change its action RNG stream when
    # observation noise is enabled.
    if isinstance(policy, str) and policy == 'random':
        return int(rng.integers(4))
    measured = np.array(obs, copy=True)
    if noise:
        measured[:6] += rng.normal(0, noise, size=6)
    if isinstance(policy, str) and policy == 'heuristic':
        return int(heuristic(env.unwrapped, measured))
    return int(policy.predict(measured, deterministic=True)[0])

def episode(policy, seed, scenario='nominal', trace=False, env=None, on_step=None):
    own_env = env is None
    env = env or make_env(scenario)
    obs, _ = env.reset(seed=int(seed))
    rng = np.random.default_rng(int(seed) + 1_000_000)
    rows, total, main, side = [], 0., 0, 0
    contact_step, contact_vy, contact_vx, contact_angle = None, None, None, None
    airborne_after_contact, had_contact = 0, False
    for step in range(1, 1001):
        before = obs.copy()
        action = decide(policy, env, obs, rng, SCENARIOS[scenario].get('observation_noise', 0.))
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        main += action == 2
        side += action in (1, 3)
        if contact_step is None and (obs[6] or obs[7]):
            contact_step, contact_vy = step, float(before[3])
            contact_vx, contact_angle = float(before[2]), float(before[4])
        touching = bool(obs[6] or obs[7])
        if had_contact and not touching:
            airborne_after_contact += 1
        had_contact = touching
        row = dict(step=step, action=action, reward=float(reward), cumulative_return=total,
                   **{k: float(v) for k, v in zip(('x','y','vx','vy','angle','angular_velocity','left_contact','right_contact'), obs)})
        if trace:
            rows.append(row)
        if on_step:
            on_step(env, row)
        if terminated or truncated:
            break
    raw = env.unwrapped
    asleep = not raw.lander.awake
    crashed = bool(raw.game_over)
    out = abs(float(obs[0])) >= 1.
    success = bool(terminated and asleep and not crashed and not out)
    on_pad = bool(success and raw.helipad_x1 <= raw.lander.position.x <= raw.helipad_x2
                  and obs[6] and obs[7])
    # Exclusive outcome labels make failure-composition plots interpretable.
    outcome = ('crashed' if crashed else 'out_of_bounds' if out else
               'pad_landing' if on_pad else 'off_pad_landing' if success else
               'timeout' if truncated else 'other')
    result = dict(seed=int(seed), scenario=scenario, environment_version=getattr(raw,'environment_version','legacy-v3'),
        total_return=total, length=step,
        success=int(success), pad_success=int(on_pad), return_ge_200=int(total>=200),
        crashed=int(crashed), out_of_bounds=int(out), timeout=int(truncated),
        main_steps=main, side_steps=side, fuel_penalty=.3*main+.03*side,
        final_x=float(obs[0]), final_vx=float(obs[2]), final_vy=float(obs[3]),
        final_angle=float(obs[4]), first_contact_step=contact_step,
        first_contact_vy=contact_vy, first_contact_vx=contact_vx, first_contact_angle=contact_angle,
        airborne_after_contact=airborne_after_contact, outcome=outcome, terminal_reward=float(reward))
    if own_env:
        env.close()
    return result, rows

def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
