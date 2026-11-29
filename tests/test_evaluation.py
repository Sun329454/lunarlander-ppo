import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lunarlander.common import episode
from lunarlander.evaluate import summarize, wilson, main


class EvaluationChecks(unittest.TestCase):
    def test_failure_labels_and_rates_are_consistent(self):
        rows=[]
        for seed in range(7,12):
            result,_=episode('heuristic',seed,'wind')
            rows.append(dict(policy='heuristic',group='heuristic',training_seed=None,**result))
            self.assertEqual(result['outcome']=='pad_landing',bool(result['pad_success']))
        summary=summarize(rows)[0]
        self.assertAlmostEqual(sum(v for k,v in summary.items() if k.startswith('outcome_')),1.0)
        self.assertEqual(summary['n'],5)
        self.assertLessEqual(summary['pad_ci_low'],summary['pad_success'])
        self.assertGreaterEqual(summary['pad_ci_high'],summary['pad_success'])

    def test_wilson_handles_extreme_outcomes(self):
        low,high=wilson(0,100)
        self.assertAlmostEqual(low,0)
        self.assertGreater(high,0)
        low,high=wilson(100,100)
        self.assertLess(low,1)
        self.assertAlmostEqual(high,1)

    def test_existing_evaluation_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'evidence.csv'
            path.write_text('original evidence',encoding='utf-8')
            with patch('sys.argv',['evaluate','--policies','heuristic','--output',directory]), self.assertRaises(FileExistsError):
                main()
            self.assertEqual(path.read_text(encoding='utf-8'),'original evidence')


if __name__=='__main__':
    unittest.main()
