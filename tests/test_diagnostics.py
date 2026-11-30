import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from lunarlander.common import episode
from lunarlander.diagnose import diagnose_episode, stable_failure_reason, main
from lunarlander.analyze_diagnostics import failure_tables, behavioral_table, pair_episodes, select_cases
from lunarlander.audit_contacts import ground_contacts


class DiagnosticChecks(unittest.TestCase):
    def test_physical_contact_counts_only_touching_ground_edges(self):
        ground,other=object(),object()
        leg=SimpleNamespace(contacts=[
            SimpleNamespace(other=ground,contact=SimpleNamespace(touching=True)),
            SimpleNamespace(other=ground,contact=SimpleNamespace(touching=False)),
            SimpleNamespace(other=other,contact=SimpleNamespace(touching=True))])
        self.assertEqual(ground_contacts(leg,ground),1)
        leg.contacts=[]
        self.assertEqual(ground_contacts(leg,ground),0)

    def test_liftoff_rate_reports_contact_conditioned_denominator(self):
        result,_=diagnose_episode('heuristic',90000,'wind')
        contact={**result,'group':'dr','first_contact_step':1,'airborne_after_contact':1}
        airborne={**result,'group':'dr','first_contact_step':None,'airborne_after_contact':0}
        table=behavioral_table(pd.DataFrame([contact,airborne]))
        row=table[table.outcome_subset=='all'].iloc[0]
        self.assertEqual(row.contact_n,1)
        self.assertEqual(row['contact_conditioned_liftoff_rate'],1)
        self.assertEqual(row['any_liftoff_episode_rate'],.5)

    def test_failure_table_keeps_both_failure_denominators(self):
        data=pd.DataFrame([
            dict(group='dr',scenario='wind',success=1,pad_success=1,stable_failure_reason='pad_landing',outcome='pad_landing'),
            dict(group='dr',scenario='wind',success=1,pad_success=0,stable_failure_reason='center_outside_only',outcome='off_pad_landing'),
            dict(group='dr',scenario='wind',success=1,pad_success=0,stable_failure_reason='center_inside_missing_contact',outcome='off_pad_landing'),
            dict(group='dr',scenario='wind',success=0,pad_success=0,stable_failure_reason='not_stable',outcome='crashed')])
        table=failure_tables(data).set_index('reason')
        self.assertAlmostEqual(table.rate.sum(),1)
        self.assertEqual(table.loc['center_outside_only','rate'],.25)
        self.assertEqual(table.loc['center_outside_only','fraction_of_stable_nonpad'],.5)

    def test_pairing_and_case_selection_reject_missing_pairs(self):
        rows=[]
        for seed,c_pad,d_pad in [(90002,0,1),(90001,1,0),(90000,0,1)]:
            for group,pad in [('control',c_pad),('dr',d_pad)]:
                rows.append(dict(group=group,training_seed=42,scenario='wind',seed=seed,
                    pad_success=pad,success=1,trace_file=f'{group}/{seed}',
                    stable_failure_reason='pad_landing' if pad else 'center_outside_only',
                    outcome='pad_landing' if pad else 'off_pad_landing'))
        data=pd.DataFrame(rows)
        cases=select_cases(pair_episodes(data))
        self.assertEqual(cases[0]['selected']['seed'],90000)
        self.assertEqual(cases[1]['selected']['seed'],90001)
        self.assertIsNone(cases[2]['selected'])
        with self.assertRaises(ValueError):
            pair_episodes(data.iloc[:-1])

    def test_stable_failure_reasons_are_exclusive_and_complete(self):
        self.assertEqual(stable_failure_reason(True,True,True),'pad_landing')
        self.assertEqual(stable_failure_reason(True,False,True),'center_outside_only')
        self.assertEqual(stable_failure_reason(True,True,False),'center_inside_missing_contact')
        self.assertEqual(stable_failure_reason(True,False,False),'center_outside_missing_contact')
        self.assertEqual(stable_failure_reason(False,True,True),'not_stable')

    def test_read_only_telemetry_preserves_original_episode_and_accounting(self):
        original,plain=episode('heuristic',90000,'wind',trace=True)
        result,trace=diagnose_episode('heuristic',90000,'wind')
        for key in original:
            self.assertEqual(result[key],original[key],key)
        for first,second in zip(plain,trace):
            for key in first:
                self.assertEqual(first[key],second[key],key)
        self.assertEqual(len(trace),result['length'])
        self.assertEqual(result['both_legs_contact'],int(bool(trace[-1]['left_contact'] and trace[-1]['right_contact'])))
        self.assertAlmostEqual(result['main_duty'],result['main_steps']/len(trace))
        self.assertEqual(result['action_switches'],sum(a['action']!=b['action'] for a,b in zip(trace,trace[1:])))
        limit=result['first_contact_step'] or (len(trace)+1)
        low=[r for r in trace if r['step']<limit and 0<=r['y']<=0.3]
        self.assertEqual(result['low_altitude_n'],len(low))
        if low:
            self.assertAlmostEqual(result['low_altitude_mean_abs_vx'],np.mean([abs(r['vx']) for r in low]))
        self.assertGreater(result['pad_half_width_m'],0)

    def test_seeded_diagnostics_replay(self):
        a,trace=diagnose_episode('random',90001,'wind_only_20')
        b,other=diagnose_episode('random',90001,'wind_only_20')
        self.assertEqual(a,b)
        self.assertEqual(trace,other)

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            sentinel=Path(directory)/'keep'; sentinel.write_text('evidence')
            with patch('sys.argv',['diagnose','--output',directory]), self.assertRaises(FileExistsError):
                main()
            self.assertEqual(sentinel.read_text(),'evidence')

