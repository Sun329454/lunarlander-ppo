import tempfile
import unittest
from pathlib import Path
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
from lunarlander.randomization import RandomWind, DR_CONFIG
from lunarlander.train import Validation


class RandomizationChecks(unittest.TestCase):
    def test_seeded_parameter_and_physics_replay(self):
        env=RandomWind(gym.make('LunarLander-v3'))
        try:
            def sequence():
                output=[]
                for i in range(20):
                    obs, info=env.reset(seed=42 if i==0 else None)
                    self.assertLessEqual(info['wind_power'],DR_CONFIG['wind_high'])
                    self.assertLessEqual(info['turbulence_power'],DR_CONFIG['turbulence_high'])
                    output.append((obs.tolist(),info))
                    for action in (2,0,1):
                        obs,reward,_,_,_=env.step(action)
                        output.append((obs.tolist(),reward))
                return output
            self.assertEqual(sequence(),sequence())
        finally:
            env.close()

    def test_all_nominal_exactly_matches_original(self):
        wrapped=RandomWind(gym.make('LunarLander-v3'),nominal_probability=1)
        plain=gym.make('LunarLander-v3')
        try:
            a,_=wrapped.reset(seed=99); b,_=plain.reset(seed=99)
            np.testing.assert_array_equal(a,b)
            for action in [2,0,1,3]*10:
                a=wrapped.step(action); b=plain.step(action)
                np.testing.assert_array_equal(a[0],b[0])
                self.assertEqual(a[1:4],b[1:4])
        finally:
            wrapped.close(); plain.close()

    def test_parameters_are_applied_before_first_physics_step(self):
        randomized=RandomWind(gym.make('LunarLander-v3'),nominal_probability=0,
                              wind_low=15,wind_high=15,turbulence_low=1.5,turbulence_high=1.5)
        fixed=gym.make('LunarLander-v3',enable_wind=True,wind_power=15,turbulence_power=1.5)
        try:
            a,_=randomized.reset(seed=77); b,_=fixed.reset(seed=77)
            np.testing.assert_array_equal(a,b)
        finally:
            randomized.close(); fixed.close()

    def test_validation_includes_last_optimizer_update(self):
        torch.set_num_threads(1)
        env=DummyVecEnv([lambda:gym.make('LunarLander-v3',max_episode_steps=8)])
        try:
            model=PPO('MlpPolicy',env,n_steps=8,batch_size=8,n_epochs=1,seed=4)
            class Observer(Validation):
                def evaluate(self):
                    self.history.append(dict(timesteps=self.num_timesteps,updates=self.model._n_updates))
            with tempfile.TemporaryDirectory() as folder:
                callback=Observer(Path(folder),every=8)
                model.learn(24,callback=callback)
                self.assertEqual(callback.history,[dict(timesteps=8,updates=1),dict(timesteps=16,updates=2),
                                                   dict(timesteps=24,updates=3)])
        finally:
            env.close()


if __name__=='__main__':
    unittest.main()
