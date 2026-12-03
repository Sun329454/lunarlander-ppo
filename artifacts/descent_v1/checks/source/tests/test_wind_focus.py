import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_util import make_vec_env

from lunarlander.common import make_env
from lunarlander.randomization import make_randomized_env
from lunarlander.rewards import make_training_env
from lunarlander.study_wind_focus import make_protocol, engineering_target_met
from lunarlander.wind_focus import FocusedWind, make_wind_training_env


class WindFocusChecks(unittest.TestCase):
    def test_uniform_instrumentation_preserves_original_trajectory(self):
        old = make_randomized_env('contact-v1')
        new = make_wind_training_env('contact-v1','uniform')
        try:
            for episode in range(4):
                a,ia = old.reset(seed=42 if episode==0 else None)
                b,ib = new.reset(seed=42 if episode==0 else None)
                np.testing.assert_array_equal(a,b)
                for key,value in ia.items(): self.assertEqual(value,ib[key])
                for t in range(70):
                    a,ra,ta,xa,ia = old.step(t%4); b,rb,tb,xb,ib = new.step(t%4)
                    np.testing.assert_array_equal(a,b)
                    self.assertEqual((ra,ta,xa),(rb,tb,xb))
                    if ta or xa: break
        finally: old.close(); new.close()

    def test_focused_sampling_bounds_replay_and_before_initial_physics(self):
        a = make_wind_training_env(distribution='focused-v1'); b = make_wind_training_env(distribution='focused-v1')
        try:
            counts = dict(nominal=0,full_range=0,medium_strong=0); corner = 0
            for index in range(2400):
                obs,info = a.reset(seed=42 if index==0 else None)
                counts[info['wind_band']] += 1; corner += info['hard_corner']
                if index<20:
                    other,other_info = b.reset(seed=42 if index==0 else None)
                    np.testing.assert_array_equal(obs,other); self.assertEqual(info,other_info)
                if info['wind_band']=='nominal':
                    self.assertEqual((info['enable_wind'],info['wind_power'],info['turbulence_power']),(0,0,0))
                else:
                    low_w,low_t = (10,1) if info['wind_band']=='medium_strong' else (0,0)
                    self.assertTrue(low_w<=info['wind_power']<=20); self.assertTrue(low_t<=info['turbulence_power']<=2)
            for band,target in [('nominal',.25),('full_range',.50),('medium_strong',.25)]:
                self.assertLess(abs(counts[band]/2400-target),.04)
            self.assertLess(abs(corner/2400-.09375),.025)
            # Compare against a raw environment configured before reset, including its first physics step.
            obs,info = a.reset(seed=51)
            raw = make_env(environment_version='contact-v1')
            try:
                raw.unwrapped.enable_wind = bool(info['enable_wind'])
                raw.unwrapped.wind_power = info['wind_power']; raw.unwrapped.turbulence_power = info['turbulence_power']
                expected,_ = raw.reset(seed=51); np.testing.assert_array_equal(obs,expected)
                for action in (0,2,1,3,2):
                    actual = a.step(action); expected = raw.step(action)
                    np.testing.assert_array_equal(actual[0],expected[0]); self.assertEqual(actual[1:4],expected[1:4])
            finally: raw.close()
        finally: a.close(); b.close()

    def test_exposure_covers_partial_episodes_and_vector_auto_resets(self):
        env = make_vec_env(lambda:make_training_env(domain='randomized',wind_distribution='focused-v1'),n_envs=2,seed=42)
        try:
            env.reset(); endings = 0
            for _ in range(210):
                _,_,done,_ = env.step(np.array([0,0])); endings += int(done.sum())
            exposure = env.env_method('get_wind_exposure')
            self.assertEqual(sum(v['steps'] for e in exposure for v in e['categories'].values()),420)
            self.assertEqual(sum(v['episodes_started'] for e in exposure for v in e['categories'].values()),endings+2)
            self.assertGreater(endings,0)
        finally: env.close()

    def test_protocol_is_paired_and_separates_validation_test_demo_seeds(self):
        with tempfile.TemporaryDirectory() as temp:
            p = make_protocol(Path(temp)/'study')
        self.assertEqual(p['additional_steps_per_run'],1048576)
        self.assertEqual(len(p['policies']),7)
        validation = set(range(p['validation']['seed_start'],p['validation']['seed_start']+p['validation']['episodes']))
        test = set(range(p['final_test']['seed_start'],p['final_test']['seed_start']+p['final_test']['episodes_per_policy_scenario']))
        self.assertFalse(validation & test)
        self.assertNotIn(p['demos']['episode_seed'],validation|test)
        for seed in p['train_seeds']:
            pair = [s for s in p['policies'] if s.get('training_seed')==seed]
            self.assertEqual({s['wind_distribution'] for s in pair},{'uniform','focused-v1'})
            self.assertEqual({s['reward_version'] for s in pair},{'goal-v1'})

    def test_invalid_distribution_is_rejected(self):
        with self.assertRaises(ValueError): make_training_env(domain='nominal',wind_distribution='focused-v1')
        with self.assertRaises(ValueError): make_wind_training_env(distribution='unknown')

    def test_engineering_threshold_uses_exact_counts_at_five_percentage_points(self):
        p = dict(smoke=False,engineering_targets=dict(primary_improvement_pp=5,nominal_drop_limit_pp=3,positive_training_pairs_min=2))
        self.assertTrue(engineering_target_met(p,15,-9,300,2))
        self.assertFalse(engineering_target_met(p,14,0,300,3))
        self.assertFalse(engineering_target_met(p,15,-10,300,3))
        self.assertFalse(engineering_target_met(p,15,0,300,1))
        self.assertFalse(engineering_target_met({**p,'smoke':True},15,0,300,3))


if __name__=='__main__': unittest.main()
