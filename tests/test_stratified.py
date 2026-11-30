import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from lunarlander.common import episode
from lunarlander.measurement import measured_episode
from lunarlander.stratified import StratifiedWind, selection_key
from lunarlander.study_p1b import main
from lunarlander import analyze_p1b
import pandas as pd


class StratifiedChecks(unittest.TestCase):
    def test_physical_summary_is_recomputed_from_episode_evidence(self):
        rows=[]
        for seed in (90050,90051):
            result,_=measured_episode('heuristic',seed,'nominal')
            rows.append(dict(policy='heuristic',group='heuristic',training_seed=None,**result))
        summary=analyze_p1b.summarize_evidence(pd.DataFrame(rows))
        self.assertEqual(summary.iloc[0]['n'],2)
        self.assertAlmostEqual(summary.iloc[0]['physical_pad_success'],np.mean([r['physical_pad_success'] for r in rows]))
        self.assertAlmostEqual(summary.iloc[0]['mean_return'],np.mean([r['total_return'] for r in rows]))

    def test_measurement_preserves_legacy_trajectory_and_uses_physical_contacts(self):
        old,trace=episode('heuristic',90050,'wind',trace=True)
        new,other=measured_episode('heuristic',90050,'wind',trace=True)
        self.assertEqual(trace,other)
        for key in old:
            self.assertEqual(old[key],new[key])
        self.assertEqual(new['physical_pad_success'],int(bool(new['success'] and new['center_in_pad'] and
                         new['physical_left_contacts'] and new['physical_right_contacts'])))

    def test_stratified_replays_and_samples_all_four_categories(self):
        def sequence():
            env=StratifiedWind(gym.make('LunarLander-v3'))
            try:
                rows=[]
                for i in range(400):
                    obs,info=env.reset(seed=8 if i==0 else None)
                    category=info['wind_category']
                    if category=='nominal':
                        self.assertEqual(info['enable_wind'],0)
                    if category=='pure_wind':
                        self.assertEqual(info['turbulence_power'],0)
                    if category=='pure_turbulence':
                        self.assertEqual(info['wind_power'],0)
                    rows.append((category,info['wind_power'],info['turbulence_power'],obs.tolist()))
                return rows
            finally:
                env.close()
        rows=sequence()
        self.assertEqual(rows,sequence())
        names=[r[0] for r in rows]
        self.assertEqual(set(names),{'nominal','pure_wind','pure_turbulence','combined'})
        for name in set(names):
            self.assertTrue(60<names.count(name)<140)

    def test_selection_guard_and_tie_break_are_explicit(self):
        self.assertGreater(selection_key(.90,.30,200),selection_key(.88,.90,300))
        self.assertGreater(selection_key(.95,.40,200),selection_key(.99,.30,300))
        self.assertGreater(selection_key(.88,.10,100),selection_key(.86,.80,300))

    def test_existing_study_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'keep'; path.write_text('evidence')
            with patch('sys.argv',['study_p1b','train','--output',directory]), self.assertRaises(FileExistsError):
                main()
            self.assertEqual(path.read_text(),'evidence')
