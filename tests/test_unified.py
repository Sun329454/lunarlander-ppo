import unittest
from lunarlander import study_unified as u

class UnifiedTests(unittest.TestCase):
    def test_pairs_have_same_parent_and_budget(self):
        stages={s['name']:s for s in u.stage_specs(False)}
        for candidate,baseline in u.PAIRS:
            if candidate=='08_landing':
                self.assertEqual(stages[baseline]['parent'],'06_attitude')
                self.assertEqual(stages[baseline]['steps'],524288)
            else:
                self.assertEqual(stages[candidate]['parent'],stages[baseline]['parent'])
                self.assertEqual(stages[candidate]['steps'],stages[baseline]['steps'])

    def test_no_historical_parents_and_topological_order(self):
        visited=set()
        for s in u.stage_specs(False):
            self.assertTrue(s['parent'] is None or s['parent'] in visited)
            self.assertEqual(s['steps']%16384,0)
            visited.add(s['name'])
        self.assertIn('08_landing',visited)
        self.assertIn('wind_legacy',visited)
        self.assertIn('six_actions',visited)

    def test_tampered_model_cannot_resume(self):
        import tempfile,json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'final_model.zip').write_bytes(b'new')
            (p/'completed.json').write_text(json.dumps({'actual_steps':16384,'sha256':'wrong','parent_sha256':None}))
            with self.assertRaises(ValueError):u.verify_checkpoint(p,16384,None)

    def test_test_bank_disjoint(self):
        p=u.protocol(False)
        self.assertEqual(p['training_seeds'],[201,202,203,204,205])
        banks=[set(range(b['start'],b['start']+b['count'])) for b in p['banks'].values()]
        for i,a in enumerate(banks):
            for b in banks[i+1:]:self.assertFalse(a & b)

if __name__=='__main__':unittest.main()

class InferenceTests(unittest.TestCase):
    def test_nonfinite_observation_is_rejected(self):
        import numpy as np
        from lunarlander.study_probe import load
        from lunarlander.unified_policy import actor
        from lunarlander.paths import ROOT
        predict=actor(load(ROOT/'artifacts/full_pipeline_v1/seed201/01_nominal/final_model.zip'))
        with self.assertRaises(ValueError):predict(np.full(8,np.nan,dtype=np.float32))
