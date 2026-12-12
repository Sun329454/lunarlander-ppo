"""A favorable aggregate cannot hide a failed preregistered guardrail."""
import unittest
import pandas as pd
from scripts.report_axis_adaptive import compare


class AxisDecisionChecks(unittest.TestCase):
    def sample(self):
        return pd.DataFrame([dict(model=m,seed=s,wind=w,turb=t,arm=a,
            success=int(s<80 or (a=='candidate' and s<85)),timeout=0)
            for m in (42,43,44) for s in range(100) for w,t in ((0,0),(0,2),(20,2))
            for a in ('reference','candidate')])

    def test_gain_must_be_positive_and_uncertainty_resolved(self):
        d=self.sample()
        self.assertTrue(compare(d)['passed'])
        d.loc[d.arm=='candidate','success']=d.loc[d.arm=='reference','success'].to_numpy()
        self.assertFalse(compare(d)['passed'])

    def test_strong_wind_guardrail_cannot_be_hidden_by_mean(self):
        d=self.sample()
        mask=(d.arm=='candidate')&(d.wind==20)&(d.seed>=76)
        d.loc[mask,'success']=0
        r=compare(d)
        self.assertGreater(r['delta_pp'],1)
        self.assertLess(r['strong_pp'],-3)
        self.assertFalse(r['passed'])

    def test_timeout_guardrail(self):
        d=self.sample()
        d.loc[(d.arm=='candidate')&(d.seed>=90),'timeout']=1
        self.assertFalse(compare(d)['passed'])


if __name__=='__main__':unittest.main()
