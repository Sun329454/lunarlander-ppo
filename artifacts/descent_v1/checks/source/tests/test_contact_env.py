import math
from types import SimpleNamespace
import unittest

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic,ContactDetector

from lunarlander.contact_env import CountedContactDetector,CONTACT_ENV_ID
from lunarlander.common import make_env
from lunarlander import common
from lunarlander.randomization import make_randomized_env
from lunarlander.stratified import make_uniform_env,make_stratified_env
from lunarlander.audit_contacts import ground_contacts
from lunarlander.evaluate import summarize
from lunarlander.measurement import measured_episode


class Leg:
    ground_contact=False


class ContactEnvironmentChecks(unittest.TestCase):
    def test_summary_rejects_mixed_environment_versions(self):
        record,_=measured_episode('heuristic',90080)
        rows=[dict(policy='heuristic',group='heuristic',training_seed=None,
                   **{**record,'environment_version':version}) for version in ('legacy-v3','contact-v1')]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_new_entry_points_and_legacy_protocols_resolve_explicitly(self):
        self.assertEqual(common.resolve_environment_version(), 'friction-v1')
        self.assertEqual(common.resolve_environment_version(protocol={}), 'legacy-v3')
        self.assertEqual(common.resolve_environment_version(protocol={'environment_version':'contact-v1'}),'contact-v1')
        with self.assertRaises(ValueError):
            common.resolve_environment_version(protocol={'environment_version':'contact-v1'},requested='legacy-v3')
        with self.assertRaises(ValueError):
            common.resolve_environment_version(protocol={'environment_version':None})

    def test_training_factories_accept_corrected_environment_without_changing_legacy_default(self):
        for factory in (make_randomized_env,make_uniform_env,make_stratified_env):
            for version in ('legacy-v3','contact-v1'):
                env=factory(environment_version=version)
                try:
                    env.reset(seed=3)
                    self.assertEqual(isinstance(env.unwrapped.world.contactListener_keepref,CountedContactDetector),version=='contact-v1')
                finally:
                    env.close()

    def test_one_contact_ending_keeps_other_contact_active(self):
        left,right=Leg(),Leg()
        env=SimpleNamespace(legs=[left,right],moon=object(),lander=object(),game_over=False)
        listener=CountedContactDetector(env)
        def contact(key,body):
            return SimpleNamespace(this=key,fixtureA=SimpleNamespace(body=body),fixtureB=SimpleNamespace(body=env.moon))
        first,second=contact(1,left),contact(2,left)
        listener.BeginContact(first); listener.BeginContact(second)
        listener.EndContact(first)
        self.assertTrue(left.ground_contact)
        listener.EndContact(second)
        self.assertFalse(left.ground_contact)
        self.assertFalse(right.ground_contact)

    def test_duplicate_callbacks_never_clear_remaining_or_go_negative(self):
        leg=Leg()
        env=SimpleNamespace(legs=[leg,Leg()],moon=object(),lander=object(),game_over=False)
        listener=CountedContactDetector(env)
        c=SimpleNamespace(this=1,fixtureA=SimpleNamespace(body=leg),fixtureB=SimpleNamespace(body=env.moon))
        listener.BeginContact(c); listener.BeginContact(c)
        listener.EndContact(c); listener.EndContact(c)
        self.assertFalse(leg.ground_contact)
        self.assertEqual([len(s) for s in listener.active_contacts],[0,0])
        crash=SimpleNamespace(this=2,fixtureA=SimpleNamespace(body=env.lander),fixtureB=SimpleNamespace(body=env.moon))
        listener.BeginContact(crash)
        self.assertTrue(env.game_over)

    def test_real_flags_reward_and_wind_gating_match_contacts(self):
        for scenario in ('nominal','wind','wind_only_20'):
            env=make_env(scenario,environment_version='contact-v1')
            try:
                obs,info=env.reset(seed=90080)
                self.assertEqual(info['environment_version'],'contact-v1')
                raw=env.unwrapped
                self.assertIsInstance(raw.world.contactListener_keepref,CountedContactDetector)
                for _ in range(1000):
                    previous=raw.prev_shaping
                    prior_contact=bool(obs[6] or obs[7]); wind_index=getattr(raw,'wind_idx',None)
                    action=heuristic(raw,obs)
                    obs,reward,terminated,truncated,info=env.step(action)
                    contacts=[ground_contacts(leg,raw.moon) for leg in raw.legs]
                    self.assertEqual(obs[6:].tolist(),[float(n>0) for n in contacts])
                    self.assertEqual([bool(leg.ground_contact) for leg in raw.legs],[n>0 for n in contacts])
                    if raw.enable_wind:
                        self.assertEqual(raw.wind_idx,wind_index+int(not prior_contact))
                    if not terminated:
                        shaping=-100*math.hypot(float(obs[0]),float(obs[1]))-100*math.hypot(float(obs[2]),float(obs[3]))-100*abs(float(obs[4]))+10*float(obs[6])+10*float(obs[7])
                        expected=shaping-previous-(.3 if action==2 else .03 if action in (1,3) else 0)
                        self.assertAlmostEqual(reward,expected,delta=5e-4)
                    if terminated or truncated:
                        break
                old_listener=raw.world.contactListener_keepref
                obs,_=env.reset(seed=90080)
                self.assertIsNot(old_listener,raw.world.contactListener_keepref)
                self.assertEqual(obs[6:].tolist(),[0,0])
            finally:
                env.close()

    def test_reset_seed_replay_and_legacy_environment_remain_available(self):
        env=make_env('wind',environment_version='contact-v1')
        legacy=gym.make('LunarLander-v3')
        try:
            def rollout():
                obs,_=env.reset(seed=90100); rows=[obs.tolist()]
                for action in [0,2,1,3]*20:
                    obs,reward,done,truncated,_=env.step(action)
                    rows.append((obs.tolist(),reward,done,truncated))
                    if done or truncated: break
                return rows
            self.assertEqual(rollout(),rollout())
            legacy.reset(seed=90100)
            self.assertEqual(type(legacy.unwrapped.world.contactListener_keepref),ContactDetector)
            self.assertNotEqual(legacy.spec.id,CONTACT_ENV_ID)
        finally:
            env.close(); legacy.close()
