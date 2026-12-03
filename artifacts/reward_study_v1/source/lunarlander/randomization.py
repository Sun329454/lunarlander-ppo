"""Episode-wise domain randomization; physics/rewards remain Gymnasium originals."""
import gymnasium as gym
import numpy as np

from .common import ENV_ID,make_env

DR_CONFIG = dict(nominal_probability=0.25, wind_low=0.0, wind_high=20.0,
                 turbulence_low=0.0, turbulence_high=2.0)


class RandomWind(gym.Wrapper):
    """Sample BEFORE reset (reset itself advances LunarLander physics once).

    A separate RNG keeps parameter sampling out of the terrain/initial-force RNG.
    Gymnasium's own wind evolution and termination logic are unchanged.
    """
    def __init__(self, env, **config):
        super().__init__(env)
        self.config = {**DR_CONFIG, **config}
        if not 0 <= self.config['nominal_probability'] <= 1:
            raise ValueError('nominal_probability must be in [0, 1]')
        for key in ('wind', 'turbulence'):
            if not 0 <= self.config[f'{key}_low'] <= self.config[f'{key}_high']:
                raise ValueError(f'Invalid {key} range')
        self.parameter_rng = None
        self.parameters = {}

    def reset(self, *, seed=None, options=None):
        if seed is not None or self.parameter_rng is None:
            self.parameter_rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), 81923]) if seed is not None else None)
        active = self.parameter_rng.random() >= self.config['nominal_probability']
        wind = float(self.parameter_rng.uniform(self.config['wind_low'], self.config['wind_high'])) if active else 0.0
        turbulence = float(self.parameter_rng.uniform(self.config['turbulence_low'], self.config['turbulence_high'])) if active else 0.0
        raw = self.env.unwrapped
        raw.enable_wind, raw.wind_power, raw.turbulence_power = bool(active), wind, turbulence
        self.parameters = dict(enable_wind=int(active), wind_power=wind, turbulence_power=turbulence)
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, {**info, **self.parameters}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, {**info, **self.parameters}


def make_randomized_env(environment_version='legacy-v3'):
    return RandomWind(make_env(environment_version=environment_version))
