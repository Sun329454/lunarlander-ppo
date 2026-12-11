import unittest
import numpy as np
from scripts.report_touchdown import rotation_summary


class RotationDirectionChecks(unittest.TestCase):
    def test_lower_absolute_angle_can_hide_opposite_side_overshoot(self):
        s=rotation_summary(np.radians(-30),np.radians([-29,-10,0,20]))
        self.assertEqual(s['crossed_opposite_5deg'],1)
        self.assertAlmostEqual(s['opposite_peak_deg'],20)
        self.assertAlmostEqual(s['total_rotation_path_deg'],50)
        slow=rotation_summary(np.radians(-30),np.radians([-20,-10,-5]))
        self.assertEqual(slow['crossed_opposite_5deg'],0)
        self.assertEqual(slow['opposite_peak_deg'],0)

    def test_near_upright_sign_jitter_is_not_large_swing(self):
        s=rotation_summary(np.radians(2),np.radians([-1,1,-2]))
        self.assertEqual(s['crossed_opposite_5deg'],0)


if __name__=='__main__':unittest.main()
