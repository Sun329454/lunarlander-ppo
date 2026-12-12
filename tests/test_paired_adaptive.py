"""Matched statistics must reject missing pairs and preserve exact thresholds."""
import unittest
import pandas as pd
from scripts.report_adaptive import paired


class PairedChecks(unittest.TestCase):
    def data(self):
        rows=[]
        for model in (1,2,3,4,5):
            for seed in range(100):
                for wind,turb in ((0,0),(20,2)):
                    for arm in ('D0','selected'):
                        rows.append(dict(model=model,seed=seed,wind=wind,turb=turb,arm=arm,
                                         success=int(seed<90 or (arm=='selected' and seed<93)),timeout=0))
        return pd.DataFrame(rows)

    def test_exact_three_percentage_points_passes(self):
        result=paired(self.data(),'selected')
        self.assertAlmostEqual(result['delta_pp'],3)
        self.assertTrue(result['passed'])

    def test_missing_and_duplicate_pairs_rejected(self):
        d=self.data()
        with self.assertRaises(ValueError):paired(d.iloc[1:],'selected')
        with self.assertRaises(ValueError):paired(pd.concat([d,d.iloc[:1]]),'selected')

    def test_model_variation_is_retained(self):
        d=self.data()
        d.loc[(d.model==1)&(d.arm=='selected'),'success']=0
        result=paired(d,'selected')
        self.assertLess(result['by_model_pp']['1'],0)
        self.assertFalse(result['passed'])


if __name__=='__main__':unittest.main()
