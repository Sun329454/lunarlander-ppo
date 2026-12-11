"""Causality, contact lockout and preservation of the frozen comparator."""
import unittest
from unittest.mock import patch
import gymnasium as gym
import numpy as np

from lunarlander.adaptive import CompensationConfig, ConstantCompensator, OnlineCompensator
from lunarlander.study_neural_fly import Adaptive
from lunarlander.study_hover_factorial import FinalAttitude


def calibration():
    return dict(dynamics=np.zeros((24, 2)), scale=np.array([[0., 0.], [20., 0.], [0., 2.]]))


class AdaptiveChecks(unittest.TestCase):
    def setUp(self):
        self.s = np.array([.1, .3, .04, -.1, .05, .03, 0., 0.], dtype=np.float32)

    def test_no_correction_before_completed_transitions(self):
        ctrl = OnlineCompensator(calibration())
        np.testing.assert_array_equal(ctrl.observation(self.s), self.s)
        for _ in range(2):
            ctrl.update(self.s, 0, self.s)
            np.testing.assert_array_equal(ctrl.observation(self.s), self.s)
        ctrl.update(self.s, 0, self.s)
        self.assertFalse(np.array_equal(ctrl.observation(self.s), self.s))

    def test_contact_latches_until_reset(self):
        ctrl = OnlineCompensator(calibration(), CompensationConfig(warmup=1))
        ctrl.update(self.s, 0, self.s)
        touch = self.s.copy(); touch[6] = 1
        ctrl.update(self.s, 2, touch)
        ctrl.update(self.s, 2, self.s)
        np.testing.assert_array_equal(ctrl.observation(self.s), self.s)
        self.assertTrue(ctrl.closed)
        ctrl.reset()
        self.assertEqual(ctrl.samples, 0)
        self.assertFalse(ctrl.closed)

    def test_tracking_does_not_contaminate_force_estimate(self):
        zero = OnlineCompensator(calibration(), CompensationConfig(tracking_gain=0, warmup=1))
        track = OnlineCompensator(calibration(), CompensationConfig(tracking_gain=1, warmup=1))
        for _ in range(10):
            zero.update(self.s, 0, self.s)
            track.update(self.s, 0, self.s)
        np.testing.assert_array_equal(track.estimate, zero.estimate)
        np.testing.assert_array_equal(track.estimate, [0., 0.])
        self.assertFalse(np.array_equal(track.observation(self.s), zero.observation(self.s)))

    def test_zero_gain_and_copy_semantics(self):
        ctrl = OnlineCompensator(calibration(), CompensationConfig(gain=0, warmup=1))
        before = self.s.copy()
        ctrl.update(self.s, 1, self.s)
        result = ctrl.observation(self.s)
        np.testing.assert_array_equal(result, before)
        result[0] = 50
        np.testing.assert_array_equal(self.s, before)

    def test_fade_only_changes_angle_reference(self):
        ctrl = OnlineCompensator(calibration(), CompensationConfig(warmup=1, tracking_gain=0))
        ctrl.samples = 1; ctrl.estimate[:] = 1
        ground = self.s.copy(); ground[1] = 0
        out = ctrl.observation(ground)
        self.assertEqual(out[4], ground[4])
        self.assertNotEqual(out[2], ground[2])
        self.assertNotEqual(out[5], ground[5])

    def test_nonfinite_and_terminal_disable(self):
        for flag in ('terminated', 'truncated'):
            ctrl = OnlineCompensator(calibration())
            ctrl.update(self.s, 0, self.s, **{flag: True})
            self.assertTrue(ctrl.closed)
        ctrl = OnlineCompensator(calibration())
        bad = self.s.copy(); bad[2] = np.nan
        ctrl.update(self.s, 0, bad)
        self.assertTrue(ctrl.closed)

    def test_invalid_config_and_calibration(self):
        for config in ({'alpha': 0}, {'gain': -1}, {'alpha': np.nan}, {'warmup': 1.5}):
            with self.assertRaises(ValueError):
                CompensationConfig(**config)
        with self.assertRaises(ValueError):
            OnlineCompensator(dict(dynamics=np.zeros((2, 2)), scale=np.zeros((3, 2))))

    def test_constant_matches_archived_matrix_update(self):
        rng = np.random.default_rng(29)
        fit = calibration()
        old = Adaptive('constant', 1., None, fit)
        new = ConstantCompensator(fit)
        def passthrough(s):
            return s
        for _ in range(100):
            after = self.s.copy(); after[:6] += rng.normal(0, .02, 6)
            action = int(rng.integers(4))
            old.update(self.s, action, after)
            new.update(self.s, action, after)
            np.testing.assert_allclose(new.disturbance, old.disturbance, atol=1e-14)
            np.testing.assert_array_equal(new.command(after, passthrough), old.command(after, passthrough))


class AttitudeLogChecks(unittest.TestCase):
    def test_cumulative_return_matches_actual_rewards(self):
        class Base(gym.Env):
            observation_space = gym.spaces.Box(-np.inf, np.inf, (8,))
            action_space = gym.spaces.Discrete(4)
            def reset(self, **kwargs):
                self.total = 0.
                return np.zeros(8), {}
            def step(self, action):
                self.total += 1.
                return np.array([0, .02, 0, -.1, .35, .3, 0, 0]), 1., False, False, {'training_episode_return': self.total}
        env = FinalAttitude(Base(), conditional=False)
        env.reset()
        total = 0.
        for _ in range(5):
            _, reward, _, _, info = env.step(0)
            total += reward
            self.assertAlmostEqual(info['training_episode_return'], total)
        env.reset()
        self.assertEqual(env.attitude_total, 0.)


if __name__ == '__main__':
    unittest.main()
