"""Recompute P1-A diagnostics and shadow contact accounting from saved traces."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lunarlander.analyze_diagnostics import audit, pair_episodes


def verify(diagnosis,contacts,analysis):
    data=pd.read_csv(diagnosis/'episodes.csv')
    metadata=json.loads((diagnosis/'protocol.json').read_text())
    primary=audit(data,metadata,diagnosis)
    contact=pd.read_csv(contacts/'episodes.csv')
    keys=['policy','scenario','seed']
    merged=contact.merge(data[keys+['center_in_pad','success','pad_success','length','first_contact_step']],
                         on=keys,validate='one_to_one',suffixes=('','_original'))
    assert len(merged)==len(data)==len(contact)
    hashes=json.loads((contacts/'audit.json').read_text())['trace_sha256']
    for row in merged.itertuples():
        path=(contacts/row.contact_trace).resolve()
        assert path.is_relative_to(contacts.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[row.contact_trace]
        trace=pd.read_csv(path)
        assert len(trace)==row.length==row.length_original
        assert row.success==row.success_original and row.pad_success==row.pad_success_original
        assert row.center_in_pad==row.center_in_pad_original
        touching=(trace.left_active_contacts>0)|(trace.right_active_contacts>0)
        both=bool(trace.iloc[-1].left_active_contacts and trace.iloc[-1].right_active_contacts)
        assert both==bool(row.physical_both_contact)
        assert bool(row.shadow_pad_success)==bool(row.success and row.center_in_pad and both)
        first=int(trace.loc[touching,'step'].iloc[0]) if touching.any() else None
        assert (first if first is not None else -1)==(row.first_contact_step if pd.notna(row.first_contact_step) else -1)
        transitions=int((touching.shift(fill_value=False)&~touching).sum())
        assert transitions==row.physical_liftoffs
        negatives=((trace.left_flag==0)&(trace.left_active_contacts>0))|((trace.right_flag==0)&(trace.right_active_contacts>0))
        positives=((trace.left_flag==1)&(trace.left_active_contacts==0))|((trace.right_flag==1)&(trace.right_active_contacts==0))
        assert int(negatives.sum())==row.false_negative_contact_frames
        assert int(positives.sum())==row.false_positive_contact_frames
        assert row.replay_matches_original
    for folder in (diagnosis,contacts,analysis):
        assert (folder/'completed.json').exists()
        source=json.loads((folder/'provenance.json').read_text())
        for name,digest in source['source_sha256'].items():
            snapshot=(folder/'source'/name).resolve()
            assert snapshot.is_relative_to((folder/'source').resolve())
            assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==digest
    inputs=json.loads((analysis/'inputs.json').read_text())['sha256']
    for name,digest in inputs.items():
        assert hashlib.sha256((diagnosis/name).read_bytes()).hexdigest()==digest
    for name,digest in json.loads((analysis/'contact_inputs.json').read_text()).items():
        assert hashlib.sha256((contacts/name).read_bytes()).hexdigest()==digest
    environment=json.loads((contacts/'protocol.json').read_text())
    assert hashlib.sha256((contacts/'gymnasium_lunar_lander.py').read_bytes()).hexdigest()==environment['environment_source_sha256']
    failure=pd.read_csv(analysis/'failure_reasons.csv')
    reported=failure.groupby(['group','scenario']).n.sum().sort_index()
    expected=data.groupby(['group','scenario']).size().sort_index()
    assert reported.index.equals(expected.index) and np.array_equal(reported,expected)
    return dict(passed=True,diagnostic_episodes=len(data),paired_episodes=len(pair_episodes(data)),
                replayed_contact_episodes=len(contact),trace_files=primary['trace_files']+len(hashes),
                first_contact_timings_match=True,source_snapshots_verified=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--diagnosis',type=Path,required=True)
    parser.add_argument('--contact-audit',type=Path,required=True)
    parser.add_argument('--analysis',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(verify(args.diagnosis,args.contact_audit,args.analysis),indent=2))


if __name__=='__main__':
    main()
