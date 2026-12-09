"""Versioned terminal reward alignment, with original-return accounting."""
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_W
from .landing import landing_state
from .contact_env import ALIGNED_ENVIRONMENTS,DEFAULT_ENVIRONMENT
from .descent import descent_reference, descent_cost, angle_relief_potential

from .hover import GROUPS as HOVER_GROUPS, HoverWindow

REWARD_VERSIONS = ('original', 'goal-v1', 'descent-v1', 'attitude-v1', 'lateral-v1', 'outward-v1') + HOVER_GROUPS
ATTITUDE_CONFIG = dict(max_height=0.30, angle_scale=0.35, max_cost=0.50)
LATERAL_CONFIG = dict(max_height=0.45, excess_scale=0.15, max_cost=1.0)
OUTWARD_CONFIG = dict(max_height=0.45, edge_start_fraction=0.5, speed_scale=0.35, max_cost=1.0)
GOAL_REWARD = dict(target_landing=100.0, other_stable_landing=0.0, failure=-100.0)


def attitude_cost(observation):
    """Bounded tilt penalty during low-altitude flight."""
    _, height, _, _, angle, _, left, right = observation
    if left or right:
        return 0.
    c = ATTITUDE_CONFIG
    height_weight = max(0., 1. - max(0., float(height)) / c['max_height'])
    relative_angle = min(1., abs(float(angle)) / c['angle_scale'])
    return c['max_cost'] * height_weight * relative_angle**2


def pad_bounds_normalized(raw):
    half_width = VIEWPORT_W / SCALE / 2
    return (raw.helipad_x1 / half_width - 1, raw.helipad_x2 / half_width - 1)


def lateral_cost(observation, bounds):
    """Charge only for low-altitude flight beyond the platform's lateral bounds."""
    x, height, *_, left, right = map(float, observation)
    if left or right:
        return 0.
    lower, upper = bounds
    excess = max(0., lower - x, x - upper)
    c = LATERAL_CONFIG
    height_weight = max(0., 1. - max(0., height) / c['max_height'])
    return c['max_cost'] * height_weight * min(1., excess / c['excess_scale'])**2


def outward_components(x, vx, bounds):
    """Return boundary weight and positive outward speed in observation units."""
    lower, upper = bounds
    half_width = (upper - lower) / 2
    offset = x - (lower + upper) / 2
    fraction = OUTWARD_CONFIG['edge_start_fraction']
    edge_weight = max(0., min(1., (abs(offset) / half_width - fraction) / (1. - fraction)))
    outward_speed = max(0., vx if offset >= 0. else -vx)
    return edge_weight, outward_speed


def outward_cost(observation, bounds):
    """Penalize flying outward near either edge, including just inside the pad."""
    x, height, vx, _, _, _, left, right = map(float, observation)
    if left or right:
        return 0.
    edge_weight, outward_speed = outward_components(x, vx, bounds)
    c = OUTWARD_CONFIG
    height_weight = max(0., 1. - max(0., height) / c['max_height'])
    return c['max_cost'] * height_weight * edge_weight * min(1., outward_speed / c['speed_scale'])**2


class LandingReward(gym.Wrapper):
    """Goal alignment, optionally with observation-only descent guidance.

    The wrapper sits outside TimeLimit, so a timeout is never given a success
    bonus. goal-v1 retains dense shaping; descent-v1 adds flight guidance.
    Original reward is retained in info for comparable evaluation/logs.
    """
    def __init__(self, env, reward_version='goal-v1'):
        if reward_version not in REWARD_VERSIONS:
            raise ValueError(f'Unknown reward version: {reward_version}')
        if reward_version != 'original' and getattr(env.unwrapped, 'environment_version', None) not in ALIGNED_ENVIRONMENTS:
            raise ValueError('Aligned rewards require a corrected-contact environment')
        super().__init__(env)
        self.reward_version = reward_version
        self.original_return = self.training_return = 0.0
        self.previous_relief = 0.

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.original_return = self.training_return = 0.0
        self.previous_relief = angle_relief_potential(observation) if self.reward_version == 'descent-v1' else 0.
        return observation, {**info, 'reward_version': self.reward_version}

    def step(self, action):
        observation, original, terminated, truncated, info = self.env.step(action)
        reward = float(original)
        correction = 0.
        if self.reward_version == 'descent-v1':
            relief = angle_relief_potential(observation)
            # Natural terminal rewards retain their exact goal-v1 values.
            if not terminated:
                correction = relief-self.previous_relief-descent_cost(observation)
                reward += correction
            self.previous_relief = relief
            info = {**info, **descent_reference(observation), 'descent_correction': correction}
        if self.reward_version == 'attitude-v1' and not terminated:
            reward -= attitude_cost(observation)
        if self.reward_version == 'lateral-v1' and not terminated:
            reward -= lateral_cost(observation, pad_bounds_normalized(self.env.unwrapped))
        if self.reward_version == 'outward-v1' and not terminated:
            reward -= outward_cost(observation, pad_bounds_normalized(self.env.unwrapped))
        if terminated or truncated:
            state = landing_state(self.env.unwrapped, observation, terminated, truncated)
            info = {**info, **state}
            if self.reward_version != 'original' and terminated:
                if state['crashed'] or state['out_of_bounds']:
                    reward = GOAL_REWARD['failure']
                elif state['physical_pad_success']:
                    reward = GOAL_REWARD['target_landing']
                elif state['success']:
                    reward = GOAL_REWARD['other_stable_landing']
        self.original_return += float(original)
        self.training_return += reward
        info = {**info, 'original_reward': float(original), 'reward_version': self.reward_version,
                'original_episode_return': self.original_return,
                'training_episode_return': self.training_return}
        return observation, reward, terminated, truncated, info


def make_training_env(domain='nominal', environment_version=DEFAULT_ENVIRONMENT, reward_version='goal-v1',
                      wind_distribution='uniform'):
    from .common import make_env
    from .wind_focus import make_wind_training_env, distribution_config
    if domain not in ('nominal', 'randomized'):
        raise ValueError(f'Unknown training domain: {domain}')
    distribution_config(wind_distribution)
    if domain != 'randomized' and wind_distribution != 'uniform':
        raise ValueError('Wind distribution requires domain=randomized')
    # Validate before allocating a Box2D world.
    if reward_version not in REWARD_VERSIONS or (reward_version != 'original' and environment_version not in ALIGNED_ENVIRONMENTS):
        raise ValueError('Invalid reward/environment combination')
    env = (make_wind_training_env(environment_version,wind_distribution) if domain == 'randomized'
           else make_env(environment_version=environment_version))
    if reward_version in HOVER_GROUPS:
        env = HoverWindow(LandingReward(env, "descent-v1"), change_reward=reward_version=="hover-v1",
                              reward_version=reward_version)
        return env
    return LandingReward(env, reward_version)
