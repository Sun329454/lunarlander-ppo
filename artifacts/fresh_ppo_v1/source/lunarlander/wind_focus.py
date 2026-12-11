"""Episode-wise difficulty mixture; preserve wind physics and reward rules."""
from copy import deepcopy
import gymnasium as gym
import numpy as np
from .common import make_env
from .randomization import RandomWind, make_randomized_env, DR_CONFIG

WIND_DISTRIBUTIONS = ('uniform', 'focused-v1')
FOCUS_CONFIG = dict(nominal_probability=.25, full_range_probability=.50,
                    medium_strong_probability=.25, wind_low=0., wind_high=20.,
                    turbulence_low=0., turbulence_high=2.,
                    focused_wind_low=10., focused_wind_high=20.,
                    focused_turbulence_low=1., focused_turbulence_high=2.)


def distribution_config(name):
    if name not in WIND_DISTRIBUTIONS:
        raise ValueError(f'Unknown wind distribution: {name}')
    return dict(DR_CONFIG if name == 'uniform' else FOCUS_CONFIG)


class FocusedWind(RandomWind):
    def __init__(self, env):
        super().__init__(env)

    def reset(self, *, seed=None, options=None):
        if seed is not None or self.parameter_rng is None:
            self.parameter_rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), 81923]) if seed is not None else None)
        draw = self.parameter_rng.random()
        config = FOCUS_CONFIG
        nominal_cut = config['nominal_probability']
        full_cut = nominal_cut + config['full_range_probability']
        band = 'nominal' if draw < nominal_cut else 'full_range' if draw < full_cut else 'medium_strong'
        active = band != 'nominal'
        prefix = 'focused_' if band == 'medium_strong' else ''
        wind = float(self.parameter_rng.uniform(config[prefix+'wind_low'], config[prefix+'wind_high'])) if active else 0.
        turbulence = float(self.parameter_rng.uniform(config[prefix+'turbulence_low'], config[prefix+'turbulence_high'])) if active else 0.
        raw = self.env.unwrapped
        raw.enable_wind, raw.wind_power, raw.turbulence_power = active, wind, turbulence
        self.parameters = dict(enable_wind=int(active), wind_power=wind,
                               turbulence_power=turbulence, wind_band=band)
        # LunarLander.reset advances physics; choose parameters before calling it.
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, {**info, **self.parameters}


class WindExposure(gym.Wrapper):
    """Count every training step, including unfinished episodes, without RNG draws."""
    def __init__(self, env):
        super().__init__(env)
        self.counts = {band:dict(episodes_started=0,steps=0)
                       for band in ('nominal','full_range','medium_strong')}
        self.hard = dict(episodes_started=0,steps=0)
        self.parameters = {}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        band = info.get('wind_band', 'full_range' if info['enable_wind'] else 'nominal')
        corner = int(info['wind_power'] >= 15. and info['turbulence_power'] >= 1.5)
        self.parameters = dict(wind_band=band, hard_corner=corner)
        self.counts[band]['episodes_started'] += 1
        self.hard['episodes_started'] += corner
        return obs, {**info, **self.parameters}

    def step(self, action):
        result = self.env.step(action)
        self.counts[self.parameters['wind_band']]['steps'] += 1
        self.hard['steps'] += self.parameters['hard_corner']
        obs,reward,terminated,truncated,info = result
        return obs,reward,terminated,truncated,{**info,**self.parameters}

    def get_wind_exposure(self):
        return deepcopy(dict(categories=self.counts,hard_corner=self.hard))


def make_wind_training_env(environment_version='contact-v1', distribution='uniform'):
    distribution_config(distribution)
    env = (make_randomized_env(environment_version=environment_version) if distribution == 'uniform'
           else FocusedWind(make_env(environment_version=environment_version)))
    return WindExposure(env)
