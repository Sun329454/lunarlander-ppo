"""Exercise extended observations, first-contact lockout and coupled actions."""
import unittest
import numpy as np
from lunarlander.study_hover_factorial import FinalAttitude, environment
from lunarlander.rewards import pad_bounds_normalized


class FactorialChecks(unittest.TestCase):
    def test_four_actions_match_and_combo_uses_one_step(self):
        base, six = environment('long'), environment('six')
        try:
            for seed in (42,43):
                base.reset(seed=seed)
                six.reset(seed=seed)
                for action in [0,1,2,3]*5:
                    a,ra,*_ = base.step(action)
                    b,rb,*_ = six.step(action)
                    np.testing.assert_array_equal(a,b)
                    self.assertEqual(ra,rb)
                for action in (4,5):
                    before=six.steps
                    six.step(action)
                    self.assertEqual(six.steps,before+1)
        finally:
            base.close()
            six.close()

    def test_cost_uses_first_eight_fields_and_latches_contact(self):
        from unittest.mock import patch
        wrapped=environment('angle',training=True)
        self.assertIsInstance(wrapped,FinalAttitude)
        wrapped.reset(seed=12)
        lo,hi=pad_bounds_normalized(wrapped.unwrapped)
        obs=np.array([(lo+hi)/2+.02,.01,0.,-.08,.35,.3,0.,0.,2.,0.])
        with patch.object(wrapped.env,'step',return_value=(obs,0.,False,False,{})):
            self.assertLess(wrapped.step(0)[1],0.)
            obs[2]=.3
            self.assertEqual(wrapped.step(0)[1],0.)
            obs[2]=0.
            obs[1]=.3
            self.assertEqual(wrapped.step(0)[1],0.)
            obs[1]=.01
            obs[6]=1.
            self.assertEqual(wrapped.step(0)[1],0.)
            obs[6]=0.
            self.assertEqual(wrapped.step(0)[1],0.)
        wrapped.close()
