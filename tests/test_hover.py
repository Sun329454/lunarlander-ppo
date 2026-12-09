import unittest
import gymnasium as gym
import numpy as np

from lunarlander.hover import HoverWindow
from lunarlander.descent import descent_reference


class Flight(gym.Env):
    observation_space = gym.spaces.Box(-10., 10., shape=(8,), dtype=np.float32)
    helipad_x1, helipad_x2 = 8., 12.

    def __init__(self):
        self.state = np.array([.15,.45,.2,-.20,0.,0.,0.,0.], dtype=np.float32)

    def reset(self, **kwargs):
        return self.state.copy(), {}

    def step(self, action):
        return self.state.copy(), 0., False, False, descent_reference(self.state)


class WindowTests(unittest.TestCase):
    def test_ten_actions_then_permanently_spent(self):
        control = HoverWindow(Flight())
        guided = HoverWindow(Flight(), change_reward=True)
        np.testing.assert_equal(control.reset()[0], guided.reset()[0])
        for step in range(1,12):
            a, r0, *_ = control.step(0)
            b, r1, *_ = guided.step(0)
            np.testing.assert_equal(a,b)
            self.assertEqual(r0,0.)
            self.assertEqual(a[-2],1 if step<10 else 2)
            self.assertEqual(r1<0.,step<=10)
        self.assertEqual(guided.stats['window_steps'],10)

    def test_touchdown_cancels_and_bounce_never_rearms(self):
        env = HoverWindow(Flight(), change_reward=True)
        env.reset()
        env.unwrapped.state[6] = 1.
        obs, reward, *_ = env.step(0)
        self.assertEqual((obs[-2],reward),(2,0.))
        env.unwrapped.state[6] = 0.
        self.assertEqual(env.step(0)[0][-2],2)
