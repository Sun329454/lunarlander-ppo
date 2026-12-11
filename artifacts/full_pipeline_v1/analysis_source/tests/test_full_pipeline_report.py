import unittest
import pandas as pd

from scripts.report_full_pipeline import paired, decision, matrix_audit


class FullPipelineReportTests(unittest.TestCase):
    def examples(self):
        return pd.DataFrame([dict(model=m,arm=a,wind=w,turb=t,seed=s,
            success=int(a=='candidate' and (s+m)%4!=0),timeout=0)
            for m in range(3) for a in ('baseline','candidate')
            for w,t in [(0,0),(20,2)] for s in range(20)])

    def test_pairing_rejects_missing_episode(self):
        d=self.examples()
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            paired(d.iloc[1:],'candidate','baseline')
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            matrix_audit(d.iloc[1:],range(3),('baseline','candidate'),[(0,0),(20,2)],0,20)

    def test_multiplicity_widens_identical_resampled_interval(self):
        d=self.examples();one=paired(d,'candidate','baseline');three=paired(d,'candidate','baseline',comparisons=3)
        self.assertEqual(one['delta_pp'],three['delta_pp'])
        self.assertLessEqual(three['ci_pp'][0],one['ci_pp'][0])
        self.assertGreaterEqual(three['ci_pp'][1],one['ci_pp'][1])

    def test_validation_failure_and_regression_override_average_gain(self):
        r=paired(self.examples(),'candidate','baseline')
        self.assertTrue(decision(r))
        self.assertFalse(decision(r,eligible=False))
        self.assertFalse(decision(dict(r,nominal_pp=-3.01)))
        self.assertFalse(decision(dict(r,ci_pp=[0,5])))
