import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np

from lunarlander.common import SCENARIOS, make_env
from lunarlander.landing import landing_state
from lunarlander.rewards import LandingReward, make_training_env
from lunarlander.train import Validation, main as train_main


class LandingFixture(gym.Env):
    environment_version='contact-v1'
    action_space=gym.spaces.Discrete(4)
    observation_space=gym.spaces.Box(-np.inf,np.inf,(8,),dtype=np.float32)

    def __init__(self,*,center=0.,contacts=(True,True),crashed=False,out=False,
                 awake=False,terminated=True,truncated=False,reward=100.):
        self.moon=object(); self.helipad_x1=-1.; self.helipad_x2=1.
        self.lander=SimpleNamespace(position=SimpleNamespace(x=center),awake=awake)
        self.game_over=crashed
        self.legs=[SimpleNamespace(ground_contact=False,contacts=[
            SimpleNamespace(contact=SimpleNamespace(touching=touching),other=self.moon)]) for touching in contacts]
        self.obs=np.zeros(8,dtype=np.float32); self.obs[0]=1. if out else .1
        self.terminated=terminated; self.truncated=truncated; self.reward=reward

    def reset(self,**kwargs): return self.obs.copy(),{}
    def step(self,action): return self.obs.copy(),self.reward,self.terminated,self.truncated,{}


class RewardChecks(unittest.TestCase):
    def test_terminal_reward_matches_physical_goal_and_failure_precedence(self):
        cases=[({},100.,1),({'center':1.01},0.,0),({'center':1.0},100.,1),
               ({'contacts':(True,False)},0.,0),({'crashed':True},-100.,0),({'out':True},-100.,0)]
        for version in ('goal-v1','descent-v1'):
            for settings,expected,success in cases:
                with self.subTest(settings=settings,version=version):
                    env=LandingReward(LandingFixture(**settings),version); env.reset()
                    obs,reward,done,truncated,info=env.step(0)
                    self.assertEqual(reward,expected)
                    self.assertEqual(info['physical_pad_success'],success)
                    self.assertEqual(info['physical_pad_success'],landing_state(env.unwrapped,obs,done,truncated)['physical_pad_success'])
                    self.assertEqual(info['original_reward'],100.)
                    env.close()

    def test_descent_stationary_hover_cannot_farm_guidance_reward(self):
        raw=LandingFixture(terminated=False,awake=True,reward=0.)
        raw.obs=np.array([.3,.345,0.,0.,.2,0.,0.,0.],dtype=np.float32)
        env=LandingReward(raw,'descent-v1')
        try:
            for _ in range(2):
                env.reset()
                for _ in range(10):
                    _,reward,_,_,info=env.step(0)
                    self.assertLessEqual(reward,0.)
                    self.assertLessEqual(info['training_episode_return'],0.)
        finally:env.close()

    def test_attitude_cost_applies_only_near_ground_in_flight(self):
        raw = LandingFixture(terminated=False, awake=True, reward=2.)
        env = LandingReward(raw, 'attitude-v1')
        env.reset()
        raw.obs[1], raw.obs[4] = .1, .5
        self.assertLess(env.step(0)[1], 2.)
        raw.obs[1] = .5
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[1], raw.obs[6] = .1, 1.
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[6] = 0.
        raw.terminated, raw.game_over = True, True
        self.assertEqual(env.step(0)[1], -100.)
        env.close()

    def test_lateral_cost_is_bounded_and_only_applies_outside_pad_in_low_flight(self):
        raw = LandingFixture(terminated=False, awake=True, reward=2.)
        raw.helipad_x1, raw.helipad_x2 = 9., 11.
        env = LandingReward(raw, 'lateral-v1')
        env.reset()
        raw.obs[1] = .1
        raw.obs[0] = .05  # The fixture's platform spans [-.1, .1] in observation units.
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[0] = .4
        low = env.step(0)[1]
        self.assertGreaterEqual(low, 1.)
        self.assertLess(low, 2.)
        raw.obs[0] = -.4
        self.assertEqual(env.step(0)[1], low)
        raw.obs[1] = .5
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[1], raw.obs[6] = .1, 1.
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[6] = 0.
        raw.terminated, raw.game_over = True, True
        self.assertEqual(env.step(0)[1], -100.)
        env.close()

    def test_outward_cost_distinguishes_velocity_direction_inside_pad(self):
        raw = LandingFixture(terminated=False, awake=True, reward=2.)
        raw.helipad_x1, raw.helipad_x2 = 8., 12.
        env = LandingReward(raw, 'outward-v1')
        env.reset()
        raw.obs[0], raw.obs[1], raw.obs[2] = .15, .15, .25
        outbound = env.step(0)[1]
        self.assertGreater(outbound, 1.)
        self.assertLess(outbound, 2.)
        raw.obs[0], raw.obs[2] = -.15, -.25
        self.assertAlmostEqual(env.step(0)[1], outbound)
        raw.obs[2] = .25
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[0] = .05
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[0], raw.obs[1] = .15, .5
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[1], raw.obs[6] = .15, 1.
        self.assertEqual(env.step(0)[1], 2.)
        raw.obs[6] = 0.
        raw.terminated, raw.game_over = True, True
        self.assertEqual(env.step(0)[1], -100.)
        env.close()

    def test_timeout_does_not_receive_success_bonus(self):
        env=LandingReward(LandingFixture(terminated=False,truncated=True,reward=2.5))
        env.reset(); _,reward,_,_,info=env.step(0)
        self.assertEqual(reward,2.5); self.assertEqual(info['physical_pad_success'],0)
        # A genuine natural success on the limit step remains a success.
        both=LandingReward(LandingFixture(terminated=True,truncated=True))
        both.reset(); self.assertEqual(both.step(0)[1],100.)
        env.close(); both.close()

    def test_accounting_resets_and_original_mode_is_identity(self):
        for version,expected in [('original',100.),('goal-v1',0.)]:
            env=LandingReward(LandingFixture(center=2.),version)
            for _ in range(2):
                env.reset(); _,reward,_,_,info=env.step(0)
                self.assertEqual(reward,expected)
                self.assertEqual(info['original_episode_return'],100.)
                self.assertEqual(info['training_episode_return'],expected)
            env.close()

    def test_dense_rewards_and_dynamics_are_identical_for_fixed_actions(self):
        for scenario in ('nominal','wind'):
            base=make_env(scenario,environment_version='contact-v1')
            shaped=LandingReward(make_env(scenario,environment_version='contact-v1'))
            try:
                a,_=base.reset(seed=94000); b,_=shaped.reset(seed=94000)
                np.testing.assert_array_equal(a,b)
                for action in [0,2,1,3]*250:
                    a,r,done,trunc,_=base.step(action)
                    b,s,other_done,other_trunc,info=shaped.step(action)
                    np.testing.assert_array_equal(a,b)
                    self.assertEqual((done,trunc),(other_done,other_trunc))
                    self.assertEqual(r,info['original_reward'])
                    if not done: self.assertEqual(r,s)
                    if done or trunc: break
            finally:
                base.close(); shaped.close()

    def test_vector_monitor_records_both_rewards_after_auto_reset(self):
        from stable_baselines3.common.env_util import make_vec_env
        vector=make_vec_env(lambda:LandingReward(LandingFixture(center=2.)),n_envs=2,
            monitor_kwargs={'info_keywords':('original_episode_return','training_episode_return','reward_version')})
        try:
            vector.reset()
            for _ in range(2):
                _,rewards,done,infos=vector.step(np.array([0,0]))
                self.assertTrue(done.all()); self.assertEqual(rewards.tolist(),[0.,0.])
                for info in infos:
                    self.assertEqual(info['episode']['original_episode_return'],100.)
                    self.assertEqual(info['episode']['training_episode_return'],0.)
        finally: vector.close()

    def test_invalid_legacy_reward_is_rejected_before_run_creation(self):
        with self.assertRaises(ValueError): make_training_env(environment_version='legacy-v3')
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            with patch('sys.argv',['train','--run-dir',str(output),'--environment-version','legacy-v3','--reward-version','goal-v1']):
                with self.assertRaises(SystemExit): train_main()
            self.assertFalse(output.exists())

    def test_selection_prioritizes_qualified_physical_landing_not_score(self):
        with tempfile.TemporaryDirectory() as directory:
            callback=Validation(Path(directory),scenarios=('nominal','wind'),episodes=1,
                environment_version='contact-v1',selection='physical-pad')
            callback.model=SimpleNamespace(_n_updates=4,save=Mock())
            def run(nominal,wind,score,step):
                callback.num_timesteps=step
                def record(policy,seed,scenario,env):
                    success=nominal if scenario=='nominal' else wind
                    return dict(total_return=score,success=success,pad_success=success,
                                physical_pad_success=success,scenario=scenario),[]
                with patch('lunarlander.train.make_env',return_value=Mock()),patch('lunarlander.train.measured_episode',side_effect=record):
                    callback.evaluate()
            run(1.,0.,500.,1)
            run(1.,1.,100.,2)
            run(0.,1.,600.,3)
            best=json.loads((Path(directory)/'best_checkpoint.json').read_text())
            self.assertEqual(best['timesteps'],2)
            self.assertEqual(callback.model.save.call_count,2)


if __name__=='__main__': unittest.main()
