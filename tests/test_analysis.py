import hashlib
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from lunarlander.paths import RESULTS_DIR, RUNS_DIR
from lunarlander.analyze import main
from lunarlander.analyze_wind import main as wind_main


def hashes(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


class AnalysisChecks(unittest.TestCase):
    def test_selected_models_and_counts_write_only_to_new_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); evidence=root/'input'; evidence.mkdir()
            data=pd.read_csv(RESULTS_DIR/'episodes.csv')
            data=data[data.policy.isin(['heuristic','ppo_seed42','random']) & (data.seed<20003)]
            # The unrelated random policy has one extra episode; it must not
            # invalidate the complete PPO42/heuristic pairs.
            data=data[(data.policy=='random') | (data.seed<20002)]
            data.to_csv(evidence/'episodes.csv',index=False)
            summary=pd.read_csv(RESULTS_DIR/'summary.csv')
            summary=summary[summary.policy.isin(['heuristic','ppo_seed42','random'])].copy()
            summary['n']=summary.policy.map({'random':3,'heuristic':2,'ppo_seed42':2})
            summary.to_csv(evidence/'summary.csv',index=False)
            before=hashes(evidence)
            output=root/'analysis'
            command=['analyze','--results',str(evidence),'--runs',str(RUNS_DIR),
                     '--output',str(output),'--demos',str(root/'no-demos')]
            with patch('sys.argv',command), warnings.catch_warnings():
                warnings.simplefilter('ignore',UserWarning)
                main()
            self.assertEqual(hashes(evidence),before)
            self.assertTrue((output/'analysis.json').exists())
            self.assertTrue((output/'figures'/'test_returns.png').exists())
            captions=json.loads((output/'captions.json').read_text(encoding='utf-8'))
            self.assertIn('3',captions['test_returns.png'])
            self.assertIn('2–3',captions['test_returns.png'])
            self.assertNotIn('100',captions['test_returns.png'])
            generated=hashes(output)
            with patch('sys.argv',command), self.assertRaises(FileExistsError):
                main()
            self.assertEqual(hashes(output),generated)

    def test_wind_analysis_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); output=root/'analysis'; output.mkdir()
            sentinel=output/'evidence'; sentinel.write_text('keep')
            with patch('sys.argv',['analyze_wind','--output',str(output)]):
                with self.assertRaises(FileExistsError):
                    wind_main()
            self.assertEqual(sentinel.read_text(),'keep')

