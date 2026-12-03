"""Versioned terminal reward alignment, with original-return accounting."""
import gymnasium as gym
from .landing import landing_state
from .contact_env import ALIGNED_ENVIRONMENTS,DEFAULT_ENVIRONMENT

REWARD_VERSIONS = ('original', 'goal-v1')
GOAL_REWARD = dict(target_landing=100.0, other_stable_landing=0.0, failure=-100.0)


class LandingReward(gym.Wrapper):
    """Keep all dense shaping and engine costs; change only natural termination.

    The wrapper sits outside TimeLimit, so a timeout is never given a success
    bonus. Original reward is retained in info for comparable evaluation/logs.
    """
    def __init__(self, env, reward_version='goal-v1'):
        if reward_version not in REWARD_VERSIONS:
            raise ValueError(f'Unknown reward version: {reward_version}')
        if reward_version == 'goal-v1' and getattr(env.unwrapped, 'environment_version', None) not in ALIGNED_ENVIRONMENTS:
            raise ValueError('goal-v1 requires a corrected-contact environment')
        super().__init__(env)
        self.reward_version = reward_version
        self.original_return = self.training_return = 0.0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.original_return = self.training_return = 0.0
        return observation, {**info, 'reward_version': self.reward_version}

    def step(self, action):
        observation, original, terminated, truncated, info = self.env.step(action)
        reward = float(original)
        if terminated or truncated:
            state = landing_state(self.env.unwrapped, observation, terminated, truncated)
            info = {**info, **state}
            if self.reward_version == 'goal-v1' and terminated:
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
    if reward_version not in REWARD_VERSIONS or (reward_version == 'goal-v1' and environment_version not in ALIGNED_ENVIRONMENTS):
        raise ValueError('Invalid reward/environment combination')
    env = (make_wind_training_env(environment_version,wind_distribution) if domain == 'randomized'
           else make_env(environment_version=environment_version))
    return LandingReward(env, reward_version)
