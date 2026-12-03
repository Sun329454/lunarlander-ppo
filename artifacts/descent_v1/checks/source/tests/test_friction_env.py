import math
import unittest

import numpy as np
from Box2D import b2World
from gymnasium.envs.box2d.lunar_lander import heuristic

from lunarlander.common import make_env,resolve_environment_version
from lunarlander.contact_env import LANDING_FRICTION
from lunarlander.friction_diagnostics import contact_sample,contact_episode
from lunarlander.measurement import measured_episode
from lunarlander.rewards import make_training_env


class FrictionEnvironmentChecks(unittest.TestCase):
    def test_defaults_reward_and_reset_reapply_ground_and_leg_friction(self):
        self.assertEqual(resolve_environment_version(),'friction-v1')
        env=make_training_env(domain='randomized',wind_distribution='focused-v1')
        try:
            for seed in (42,42,43):
                obs,info=env.reset(seed=seed); raw=env.unwrapped
                self.assertEqual(raw.environment_version,'friction-v1')
                self.assertEqual(info['reward_version'],'goal-v1')
                for body in (raw.moon,*raw.legs):
                    self.assertTrue(all(f.friction==LANDING_FRICTION for f in body.fixtures))
                self.assertAlmostEqual(raw.lander.fixtures[0].friction,.1)
                for leg in raw.legs:
                    self.assertTrue(all(f.restitution==0 for f in leg.fixtures))
        finally: env.close()

    def test_identical_flight_and_terrain_before_any_contact(self):
        a=make_env('wind',environment_version='contact-v1'); b=make_env('wind',environment_version='friction-v1')
        try:
            x,_=a.reset(seed=81000); y,_=b.reset(seed=81000)
            np.testing.assert_array_equal(x,y)
            self.assertEqual(a.unwrapped.sky_polys,b.unwrapped.sky_polys)
            steps=0
            for _ in range(1000):
                action=heuristic(a.unwrapped,x)
                x,r,done,trunc,_=a.step(action); y,s,other,limit,_=b.step(action)
                if x[6] or x[7] or y[6] or y[7] or done or other: break
                np.testing.assert_array_equal(x,y); self.assertEqual(r,s); steps+=1
            self.assertGreater(steps,50)
        finally: a.close(); b.close()

    def test_real_contacts_use_high_friction_and_no_weld_is_created(self):
        env=make_env(environment_version='friction-v1'); obs,_=env.reset(seed=81000)
        try:
            samples=[]
            for _ in range(1000):
                obs,_,done,trunc,_=env.step(heuristic(env.unwrapped,obs))
                samples.extend(contact_sample(env.unwrapped)['friction'])
                self.assertEqual(len(env.unwrapped.world.joints),2)
                if done or trunc:break
            self.assertTrue(samples)
            self.assertTrue(all(abs(mu-LANDING_FRICTION)<1e-6 for mu in samples))
        finally:env.close()

    def test_high_friction_stops_a_passive_block_on_a_slope(self):
        def displacement(ground_mu,foot_mu):
            world=b2World(gravity=(0,-10)); angle=math.radians(25)
            ground=world.CreateStaticBody(angle=angle)
            ground.CreateEdgeFixture(vertices=[(-20,0),(20,0)],friction=ground_mu)
            block=world.CreateDynamicBody(position=(0,1),angle=angle)
            block.CreatePolygonFixture(box=(.2,.2),density=1,friction=foot_mu,restitution=0)
            for _ in range(100):world.Step(1/50,180,60)
            start=tuple(block.position)
            for _ in range(100):world.Step(1/50,180,60)
            return math.hypot(block.position.x-start[0],block.position.y-start[1])
        old=displacement(.1,.2); new=displacement(LANDING_FRICTION,LANDING_FRICTION)
        self.assertGreater(old,1.)
        self.assertLess(new,.001)

    def test_telemetry_does_not_change_trajectory_and_seed_replay(self):
        a=make_env('wind',environment_version='friction-v1'); b=make_env('wind',environment_version='friction-v1')
        try:
            first=contact_episode('heuristic',81000,'wind',a)
            original,_=measured_episode('heuristic',81000,'wind',env=b)
            for key,value in original.items():self.assertEqual(first[key],value)
            self.assertEqual(first,contact_episode('heuristic',81000,'wind',a))
            observed=[]
            self.assertEqual(first,contact_episode('heuristic',81000,'wind',a,on_step=lambda env,row:observed.append(row)))
            self.assertEqual(len(observed),first['length'])
            self.assertGreaterEqual(first['contact_slip_estimate_m'],0.)
        finally:a.close(); b.close()


if __name__=='__main__':unittest.main()
