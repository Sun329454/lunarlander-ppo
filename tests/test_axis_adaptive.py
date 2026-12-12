"""Axis isolation and exact reproduction protect the paired experiment."""
import unittest
import numpy as np
from lunarlander.adaptive import OnlineCompensator, CompensationConfig
from lunarlander.axis_adaptive import AxisCompensator, AxisConfig


class AxisChecks(unittest.TestCase):
    def setUp(self):
        self.fit = dict(dynamics=np.zeros((24,2)), scale=np.array([[0,0],[20,0],[0,2]]))
        self.base = CompensationConfig(alpha=.1).to_dict()
        self.s = np.array([.1,.3,.1,-.1,.2,.1,0.,0.],dtype=np.float32)

    def test_identity_matches_old_observer_and_actions(self):
        old = OnlineCompensator(self.fit, CompensationConfig(**self.base))
        new = AxisCompensator(self.fit,self.base)
        rng = np.random.default_rng(28)
        s = self.s.copy()
        for _ in range(100):
            nxt = s.copy(); nxt[:6] += rng.normal(0,.01,6)
            action = int(rng.integers(4))
            old.update(s,action,nxt); new.update(s,action,nxt)
            np.testing.assert_array_equal(old.estimate,new.estimate)
            np.testing.assert_array_equal(old.observation(nxt),new.observation(nxt))
            s = nxt

    def test_torque_change_cannot_change_force_channel(self):
        old = AxisCompensator(self.fit,self.base)
        new = AxisCompensator(self.fit,self.base,AxisConfig(.25,.5))
        nxt = self.s.copy(); nxt[2] += .3; nxt[5] += .4
        for _ in range(10):
            old.update(self.s,2,nxt); new.update(self.s,2,nxt)
        self.assertEqual(old.estimate[0],new.estimate[0])
        self.assertGreater(new.estimate[1],old.estimate[1])
        a,b = old.observation(nxt),new.observation(nxt)
        np.testing.assert_array_equal(a[[0,1,2,3,4,6,7]],b[[0,1,2,3,4,6,7]])
        self.assertNotEqual(a[5],b[5])

    def test_zero_torque_and_contact_lockout(self):
        ctrl = AxisCompensator(self.fit,self.base,AxisConfig(.25,0))
        for _ in range(10):ctrl.update(self.s,0,self.s)
        self.assertEqual(ctrl.observation(self.s)[5],self.s[5])
        touch = self.s.copy();touch[6]=1
        ctrl.update(self.s,0,touch)
        ctrl.update(self.s,0,self.s)
        np.testing.assert_array_equal(ctrl.observation(self.s),self.s)
        self.assertTrue(ctrl.closed)
        ctrl.reset();self.assertFalse(ctrl.closed)

    def test_invalid_parameters(self):
        for a,g in ((0,1),(1.1,1),(.1,-1),(np.nan,1),(.1,np.inf)):
            with self.assertRaises(ValueError):AxisConfig(a,g)


if __name__ == '__main__':unittest.main()
