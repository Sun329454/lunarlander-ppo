"""One-shot pre-contact slow-descent window, in normalized observation units."""
import gymnasium as gym
import numpy as np
import torch
from .descent import DESCENT_CONFIG, descent_reference

GROUPS = ('hover-control-v1', 'hover-v1')
CONFIG = dict(low=.15, high=.45, outward=.12, edge=.5, floor=-.03, steps=10)


class HoverWindow(gym.Wrapper):
    """Expose the same phase and remaining time in both experimental arms."""
    def __init__(self, env, change_reward=False, reward_version=None, window_steps=CONFIG['steps']):
        super().__init__(env)
        self.change_reward = change_reward
        self.window_steps = window_steps
        self.reward_version = reward_version
        box = env.observation_space
        self.observation_space = gym.spaces.Box(
            np.r_[box.low, 0, 0].astype(np.float32),
            np.r_[box.high, 2, 1].astype(np.float32))
        self.reward_adjustment = 0.

    def update_phase(self, obs, finished=False):
        from .rewards import pad_bounds_normalized
        lo, hi = pad_bounds_normalized(self.unwrapped)
        d = float(obs[0]) - (lo + hi) / 2
        u = np.sign(d) * obs[2]
        y = obs[1]
        band = CONFIG['low'] <= y <= CONFIG['high']
        stable = abs(d) <= .12 and abs(obs[2]) <= .12 and abs(obs[5]) <= .15
        reason = None
        if obs[6] or obs[7] or finished:
            reason = 'contact' if obs[6] or obs[7] else 'episode_end'
        elif self.phase == 1:
            if stable or not band or self.remaining == 0:
                reason = 'aligned' if stable else 'outside_band' if not band else 'time_limit'
        elif self.phase == 0 and band:
            width = (hi - lo) / 2
            if (abs(d) > width or (abs(d) >= width * CONFIG['edge'] and u > CONFIG['outward'])):
                ref = descent_reference(obs)['target_vy']
                if ref < CONFIG['floor']:
                    self.phase, self.remaining = 1, self.window_steps
                    self.stats.update(trigger_step=self.steps, entry_y=float(y), entry_d=abs(d),
                                      entry_u=float(u), entry_vy=float(obs[3]), entry_ref=ref)
        if reason:
            if self.phase == 1:
                self.stats.update(exit_reason=reason, window_steps=self.steps-self.stats['trigger_step'],
                                  exit_y=float(y), exit_d=abs(d), exit_u=float(u))
            self.phase, self.remaining = 2, 0
        return np.concatenate((obs, [self.phase, self.remaining / self.window_steps])).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.phase = self.remaining = self.steps = 0
        self.reward_adjustment = 0.
        self.stats = dict(trigger_step=None, window_steps=0, entry_y=None, entry_d=None,
                          entry_u=None, entry_vy=None, entry_ref=None, exit_reason=None,
                          exit_y=None, exit_d=None, exit_u=None)
        return self.update_phase(obs), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self.steps += 1
        if self.phase == 1:
            self.remaining -= 1
            if self.change_reward and not (term or trunc or obs[6] or obs[7]):
                target = info['target_vy']
                c = DESCENT_CONFIG
                def cost(v):
                    return c['velocity_cost'] * min(((obs[3]-v)/c['velocity_scale'])**2,
                                                     c['squared_error_cap'])
                adjustment = float(cost(target) - cost(max(target, CONFIG['floor'])))
                reward += adjustment
                self.reward_adjustment += adjustment
        if 'training_episode_return' in info:
            info['training_episode_return'] += self.reward_adjustment
            info['reward_version'] = self.reward_version
        return self.update_phase(obs, term or trunc), reward, term, trunc, info


def expand_checkpoint(source, destination, env):
    """Pad actor/critic input weights and their Adam moments with zeros."""
    from stable_baselines3 import PPO
    old = PPO.load(source, device='cpu')
    params = old.get_parameters()
    weights = params['policy']
    optim = params['policy.optimizer']
    names = dict(old.policy.named_parameters())
    ids = optim['param_groups'][0]['params']
    for name in ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight'):
        index = ids[list(names).index(name)]
        for mapping, key in [(weights, name)] + [(optim['state'][index], k)
                for k in ('exp_avg','exp_avg_sq')]:
            mapping[key] = torch.nn.functional.pad(mapping[key], (0, 2))
    old.observation_space = env.observation_space
    old._setup_model()
    old.set_parameters(params)
    old.save(destination)
