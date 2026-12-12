import unittest
import numpy as np
from lunarlander.landing_finish import FinishConfig,SettleGate,LandingFinish,predict_observation
from lunarlander.axis_adaptive import AxisCompensator,AxisConfig


class FinishChecks(unittest.TestCase):
    def setUp(self):
        self.obs=np.array([0.,.05,.01,-.01,.05,.01,1.,1.],dtype=np.float32)
        self.fit=dict(dynamics=np.zeros((24,2)),scale=np.array([[0.,0.],[20.,0.],[0.,2.]]))
        self.base=dict(gain=1.,alpha=.1,tracking_gain=.25,warmup=3,fade_height=.15)

    def test_gate_waits_then_releases_on_contact_loss(self):
        gate=SettleGate(FinishConfig(settle=True),(-.2,.2))
        self.assertFalse(any(gate.command_off(self.obs) for _ in range(4)))
        self.assertTrue(gate.command_off(self.obs))
        one=self.obs.copy();one[6]=0
        self.assertFalse(gate.command_off(one));self.assertEqual(gate.releases,1)
        self.assertFalse(gate.command_off(self.obs))

    def test_gate_rejects_outside_motion_and_nonfinite(self):
        for index,value in [(0,.19),(0,.3),(2,.1),(3,-.1),(4,.4),(5,.1),(1,np.nan)]:
            gate=SettleGate(FinishConfig(settle=True),(-.2,.2));bad=self.obs.copy();bad[index]=value
            self.assertFalse(any(gate.command_off(bad) for _ in range(20)))

    def test_hysteresis_retains_small_change_but_exits_large(self):
        gate=SettleGate(FinishConfig(settle=True,dwell=1),(-.2,.2))
        self.assertTrue(gate.command_off(self.obs))
        small=self.obs.copy();small[2]=.03
        self.assertTrue(gate.command_off(small))
        small[2]=.05;self.assertFalse(gate.command_off(small))

    def test_prediction_uses_normalized_kinematics_and_preserves_extra_inputs(self):
        obs=np.r_[self.obs,[2.,0.,0.,0.,0.,0.,0.]].astype('f');obs[6:8]=0;obs[2]=.2;obs[3]=-.2;obs[5]=.3
        original=obs.copy();out=predict_observation(obs,obs,.1)
        self.assertAlmostEqual(out[0]-obs[0],.01,places=6)
        self.assertAlmostEqual(out[1]-obs[1],-.0225,places=6)
        self.assertAlmostEqual(out[4]-obs[4],.075,places=6)
        np.testing.assert_array_equal(out[8:],obs[8:]);np.testing.assert_array_equal(obs,original)
        obs[6]=1;np.testing.assert_array_equal(predict_observation(obs,obs,.1),obs)

    def test_disabled_finishing_reproduces_locked_compensator(self):
        old=AxisCompensator(self.fit,self.base,AxisConfig(torque_gain=0.))
        new=LandingFinish(self.fit,self.base,FinishConfig(),(-.2,.2))
        obs=self.obs.copy();obs[6:8]=0
        policy=lambda s:int(s[2]>.02)+int(s[4]>.1)
        rng=np.random.default_rng(19)
        for _ in range(50):
            self.assertEqual(old.command(obs,policy),new.command(obs,policy))
            nxt=obs.copy();nxt[:6]+=rng.normal(0,.01,6)
            old.update(obs,1,nxt);new.update(obs,1,nxt);obs=nxt
        np.testing.assert_array_equal(old.estimate,new.compensator.estimate)

    def test_gate_only_returns_action_and_does_not_mutate_state(self):
        ctrl=LandingFinish(self.fit,self.base,FinishConfig(settle=True,dwell=1),(-.2,.2))
        before=self.obs.copy();self.assertEqual(ctrl.command(self.obs,lambda s:3),0)
        np.testing.assert_array_equal(before,self.obs)
        airborne=self.obs.copy();airborne[6:8]=0
        self.assertEqual(ctrl.command(airborne,lambda s:3),3)

    def test_invalid_config(self):
        for args in ({'lookahead':-.1},{'speed':0},{'omega':np.nan},{'dwell':0},{'dwell':1.5}):
            with self.assertRaises(ValueError):FinishConfig(**args)


if __name__=='__main__':unittest.main()
