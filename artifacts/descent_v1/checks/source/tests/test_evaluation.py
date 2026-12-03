import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from lunarlander.common import episode
from lunarlander.evaluate import summarize, wilson, main


class EvaluationChecks(unittest.TestCase):
    def test_invalid_protocol_is_rejected_before_creating_output(self):
        for policies in ([], [dict(name='bad', kind='typo', group='bad')]):
            with self.subTest(policies=policies), tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                protocol=root/'protocol.json'
                protocol.write_text(json.dumps(dict(policies=policies, final_test=dict(
                    seed_start=10, episodes_per_policy_scenario=1, scenarios={'nominal':{}}))))
                output=root/'result'
                with patch('sys.argv',['evaluate','--protocol',str(protocol),'--output',str(output)]):
                    with self.assertRaises(SystemExit) as failure:
                        main()
                self.assertEqual(failure.exception.code,2)
                self.assertFalse(output.exists())

    def test_run_name_cannot_escape_runs_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'result'
            with patch('sys.argv',['evaluate','--policies','../outside','--output',str(output)]):
                with self.assertRaises(SystemExit) as failure:
                    main()
            self.assertEqual(failure.exception.code,2)
            self.assertFalse(output.exists())

    def test_protocol_counts_must_be_integers_before_output_is_created(self):
        for episodes,seed_start in [(1.5,10),(1,10.5),(True,10)]:
            with self.subTest(episodes=episodes,seed_start=seed_start), tempfile.TemporaryDirectory() as directory:
                root=Path(directory); output=root/'result'; protocol=root/'protocol.json'
                protocol.write_text(json.dumps(dict(policies=[dict(name='heuristic',kind='heuristic',group='heuristic')],
                    final_test=dict(episodes_per_policy_scenario=episodes,seed_start=seed_start,scenarios={'nominal':{}}))))
                with patch('sys.argv',['evaluate','--protocol',str(protocol),'--output',str(output),'--workers','1']):
                    with self.assertRaises(SystemExit) as failure:
                        main()
                self.assertEqual(failure.exception.code,2)
                self.assertFalse(output.exists())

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
