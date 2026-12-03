import unittest
import numpy as np
from lunarlander.common import episode, make_env

class EnvironmentChecks(unittest.TestCase):
    def test_seed_replay_and_fuel_accounting(self):
        first,trace=episode('random',98765,trace=True)
        second,other=episode('random',98765,trace=True)
        self.assertEqual(first,second)
        self.assertEqual(trace,other)
        self.assertAlmostEqual(sum(x['reward'] for x in trace),first['total_return'])
        cost=sum(.3 if x['action']==2 else .03 if x['action'] in (1,3) else 0 for x in trace)
        self.assertAlmostEqual(cost,first['fuel_penalty'])
        self.assertFalse(first['success'] and first['crashed'])

    def test_time_limit_is_truncation(self):
        import gymnasium as gym
        env=gym.make('LunarLander-v3',max_episode_steps=1)
        env.reset(seed=42)
        _,_,terminated,truncated,_=env.step(0)
        self.assertTrue(truncated); self.assertFalse(terminated)
        env.close()

    def test_noise_and_wind_seed_replay(self):
        for scenario in ('noise','wind'):
            a,_=episode('heuristic',98765,scenario)
            b,_=episode('heuristic',98765,scenario)
            self.assertEqual(a,b)

    def test_random_policy_ignores_observation_noise(self):
        a,trace=episode('random',98765,'nominal',trace=True)
        b,noisy=episode('random',98765,'noise',trace=True)
        self.assertEqual(trace,noisy)
        self.assertEqual(a['total_return'],b['total_return'])

    def test_render_does_not_change_physics(self):
        plain,_=episode('heuristic',12345)
        env=make_env(render_mode='rgb_array')
        try: rendered,_=episode('heuristic',12345,env=env)
        finally: env.close()
        self.assertAlmostEqual(plain['total_return'],rendered['total_return'],places=5)
        self.assertEqual(plain['length'],rendered['length'])

if __name__=='__main__': unittest.main(verbosity=2)
