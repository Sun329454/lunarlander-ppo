import unittest
from lunarlander.touchdown_diagnostic import summarize,outcome


def frame(step,legs,theta=.1,omega=.2,crashed=0):
    return dict(step=step,legs=legs,theta=theta,omega=omega,vx=.4,vy=-.2,vx_world=2.,
        touch_pad=int(legs>0),center_in_pad=1,margin=.3,x_world=10.+.01*step,slip_speed=.1,
        action=0,crashed=crashed)


class TouchdownChecks(unittest.TestCase):
    def test_impact_uses_precontact_sample_and_preserves_censoring(self):
        rows=[frame(0,0,.2,.3),frame(1,1,.25,1.),frame(2,1,.3,1.2,1)]
        s=summarize(rows)
        self.assertEqual(s['pre_omega'],.3)
        self.assertAlmostEqual(s['omega_jump'],.7)
        self.assertEqual(s['first_step'],1)
        self.assertEqual(s['early_samples'],2)
        self.assertEqual(s['early_full_window'],0)
        self.assertEqual(s['crash_delay'],.02)
        self.assertIsNone(s['both_delay'])

    def test_both_legs_and_one_leg_duration_are_distinct(self):
        rows=[frame(0,0)]+[frame(i,1) for i in range(1,6)]+[frame(i,2) for i in range(6,13)]
        s=summarize(rows)
        self.assertEqual(s['longest_one_leg_seconds'],.1)
        self.assertEqual(s['both_delay'],.1)
        self.assertEqual(s['both_by_02'],1)
        self.assertEqual(s['early_samples'],11)
        self.assertEqual(s['early_full_window'],1)

    def test_no_touch_and_terminal_precedence(self):
        self.assertIsNone(summarize([frame(0,0),frame(1,0)])['first_step'])
        state=dict(physical_pad_success=0,crashed=1,out_of_bounds=1,stable_center_outside=0)
        self.assertEqual(outcome(state,True,True),'body_collision')


if __name__=='__main__':unittest.main()
