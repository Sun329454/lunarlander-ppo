import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from lunarlander.study_full_pipeline import expand_five, parent_for, own_components, STAGES


class TinyEnv(gym.Env):
    def __init__(self,n):
        self.observation_space=gym.spaces.Box(-1.,1.,(n,),dtype=np.float32)
        self.action_space=gym.spaces.Discrete(4)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape,dtype=np.float32),{}
    def step(self,action):
        return np.zeros(self.observation_space.shape,dtype=np.float32),1.,True,False,{}


class FullPipelineTests(unittest.TestCase):
    def test_expansion_preserves_policy_value_and_adam_moments(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            model=PPO('MlpPolicy',TinyEnv(10),n_steps=8,batch_size=8,n_epochs=1,seed=7,device='cpu')
            model.learn(8);model.save(folder/'source.zip')
            obs=np.linspace(-.5,.5,10,dtype=np.float32)[None]
            with torch.no_grad():
                old_prob=model.policy.get_distribution(torch.tensor(obs)).distribution.probs
                old_value=model.policy.predict_values(torch.tensor(obs))
            expand_five(folder/'source.zip',folder/'expanded.zip',TinyEnv(15))
            expanded=PPO.load(folder/'expanded.zip',device='cpu')
            x=torch.tensor(np.pad(obs,((0,0),(0,5))))
            with torch.no_grad():
                torch.testing.assert_close(old_prob,expanded.policy.get_distribution(x).distribution.probs)
                torch.testing.assert_close(old_value,expanded.policy.predict_values(x))
            a=model.get_parameters()['policy.optimizer'];b=expanded.get_parameters()['policy.optimizer']
            for idx,state in a['state'].items():
                for name,v in state.items():
                    w=b['state'][idx][name]
                    if v.ndim==2 and v.shape[-1]==10:
                        torch.testing.assert_close(v,w[:,:10]);self.assertEqual(int(torch.count_nonzero(w[:,10:])),0)
                    else:torch.testing.assert_close(v,w)

    def test_all_parents_stay_with_their_training_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for seed in (201,205):
                for idx in range(len(STAGES)):
                    parent=parent_for(root,seed,idx)
                    if idx==0:self.assertIsNone(parent)
                    else:self.assertTrue(parent.is_relative_to(root/f'seed{seed}'))
            self.assertNotEqual(parent_for(root,201,7),parent_for(root,205,7))
            # Landing starts from the original expanded attitude model, as in the
            # historical pipeline; the trained window is a separate controller.
            self.assertEqual(parent_for(root,201,6),parent_for(root,201,7))
