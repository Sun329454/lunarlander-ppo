"""Four-category wind sampling; preserve Gymnasium dynamics and reward."""
import gymnasium as gym
import numpy as np
from .common import ENV_ID,make_env
from .randomization import RandomWind,make_randomized_env


class StratifiedWind(RandomWind):
    def reset(self,*,seed=None,options=None):
        if seed is not None or self.parameter_rng is None:
            self.parameter_rng=np.random.default_rng(
                np.random.SeedSequence([int(seed),81923]) if seed is not None else None)
        category=['nominal','pure_wind','pure_turbulence','combined'][int(self.parameter_rng.integers(4))]
        wind=float(self.parameter_rng.uniform(self.config['wind_low'],self.config['wind_high'])) if category in ('pure_wind','combined') else 0.0
        turbulence=float(self.parameter_rng.uniform(self.config['turbulence_low'],self.config['turbulence_high'])) if category in ('pure_turbulence','combined') else 0.0
        raw=self.env.unwrapped
        raw.enable_wind,raw.wind_power,raw.turbulence_power=category!='nominal',wind,turbulence
        self.parameters=dict(enable_wind=int(category!='nominal'),wind_power=wind,
                             turbulence_power=turbulence,wind_category=category)
        obs,info=self.env.reset(seed=seed,options=options)
        return obs,{**info,**self.parameters}


class UniformCategory(gym.Wrapper):
    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        self.category='combined' if info['enable_wind'] else 'nominal'
        return obs,{**info,'wind_category':self.category}

    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        return obs,reward,terminated,truncated,{**info,'wind_category':self.category}


def make_uniform_env(environment_version='legacy-v3'):
    return UniformCategory(make_randomized_env(environment_version=environment_version))


def make_stratified_env(environment_version='legacy-v3'):
    return StratifiedWind(make_env(environment_version=environment_version))


def selection_key(nominal_rate,wind_rate,original_return):
    if nominal_rate>=.90:
        return (1,wind_rate,nominal_rate,original_return)
    return (0,nominal_rate,wind_rate,original_return)
