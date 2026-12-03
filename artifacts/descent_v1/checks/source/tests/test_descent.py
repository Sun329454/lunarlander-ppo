import unittest
import numpy as np
from lunarlander.common import make_env
from lunarlander.rewards import LandingReward, make_training_env
from lunarlander.descent import descent_reference, descent_cost, angle_relief_potential


class DescentChecks(unittest.TestCase):
    def test_unsettled_motion_reserves_altitude_and_stability_allows_descent(self):
        settled = np.array([0,.18,0,0,0,0,0,0.])
        self.assertLess(descent_reference(settled)['target_vy'], 0.)
        for index,value in [(0,.3),(2,.3),(5,.4)]:
            unstable = settled.copy(); unstable[index] = value
            ref = descent_reference(unstable)
            self.assertGreaterEqual(ref['target_vy'], 0.)
            self.assertEqual(ref['guidance_phase'], 'align')
        near = settled.copy(); near[1] = .03
        self.assertGreater(descent_reference(near)['target_vy'], descent_reference(settled)['target_vy'])

    def test_no_stationary_hover_bonus_and_finite_cost(self):
        rng = np.random.default_rng(9)
        for _ in range(100):
            obs = rng.uniform(-2,2,8); obs[6:] = 0
            self.assertGreaterEqual(descent_cost(obs), 0.)
            self.assertLessEqual(descent_cost(obs), 2.2)
            self.assertLessEqual(angle_relief_potential(obs), 24.)
        self.assertEqual(angle_relief_potential([0,0,0,0,.3,0,0,0]), 0.)

    def test_dynamics_unchanged_and_terminal_rewards_preserved(self):
        for scene in ('nominal','wind','combined_20_2'):
            base = LandingReward(make_env(scene,environment_version='friction-v1'), 'goal-v1')
            guided = LandingReward(make_env(scene,environment_version='friction-v1'), 'descent-v1')
            try:
                for seed in (97000,97001):
                    a,_=base.reset(seed=seed); b,_=guided.reset(seed=seed)
                    np.testing.assert_array_equal(a,b)
                    for action in [0,2,1,3]*250:
                        a,r,done,trunc,info=base.step(action)
                        b,s,done2,trunc2,other=guided.step(action)
                        np.testing.assert_array_equal(a,b)
                        self.assertEqual((done,trunc),(done2,trunc2))
                        self.assertEqual(info['original_reward'],other['original_reward'])
                        self.assertTrue(np.isfinite(s))
                        if done:
                            self.assertEqual(r,s)
                        if done or trunc: break
            finally: base.close(); guided.close()

    def test_no_physics_or_observation_changes_and_legacy_rejected(self):
        with self.assertRaises(ValueError):
            make_training_env(environment_version='legacy-v3',reward_version='descent-v1')
        env=make_training_env(reward_version='descent-v1')
        try:
            obs,_=env.reset(seed=97010)
            self.assertEqual(obs.shape,(8,))
            self.assertEqual(env.action_space.n,4)
        finally: env.close()


if __name__=='__main__': unittest.main()
