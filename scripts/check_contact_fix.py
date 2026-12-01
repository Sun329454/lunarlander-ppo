"""Developer-seed contact consistency audit, with exact legacy replay checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from lunarlander.audit_contacts import ground_contacts
from lunarlander.common import make_env,save_csv
from lunarlander.measurement import measured_episode
from lunarlander.paths import ROOT,ARTIFACTS_DIR
from lunarlander.provenance import record_provenance


def check_model(task):
    spec,version,reference,output=task
    torch.set_num_threads(1)
    model_path=ROOT/spec['model_relative_to_repo']
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=spec['model_sha256']:
        raise ValueError('Frozen reference model changed')
    model=PPO.load(model_path,device='cpu')
    original=pd.read_csv(Path(reference)/'episodes.csv')
    original=original[original.policy==spec['name']]
    rows=[]
    for record in original.to_dict('records'):
        prior=pd.read_csv(Path(reference)/record['trace_file']) if version=='legacy-v3' else None
        env=make_env(record['scenario'],environment_version=version)
        telemetry=[]; mismatches=0; count_mismatches=0
        def observe(environment,row):
            nonlocal mismatches,count_mismatches
            raw=environment.unwrapped
            native=[ground_contacts(leg,raw.moon) for leg in raw.legs]
            flags=[int(row['left_contact']),int(row['right_contact'])]
            mismatch=flags!=[int(n>0) for n in native]
            mismatches+=int(mismatch)
            detector=raw.world.contactListener_keepref
            counted=[len(s) for s in detector.active_contacts] if version=='contact-v1' else [None,None]
            count_mismatches+=int(version=='contact-v1' and counted!=native)
            if prior is not None:
                expected=prior.iloc[len(telemetry)]
                for field in ('step','action','reward','x','y','vx','vy','angle','left_contact','right_contact'):
                    if not np.isclose(row[field],expected[field],rtol=0,atol=1e-12):
                        raise ValueError(f'Legacy replay changed: {spec["name"]}/{record["seed"]}/{field}')
            telemetry.append(dict(step=row['step'],action=row['action'],reward=row['reward'],
                left_flag=flags[0],right_flag=flags[1],left_native=native[0],right_native=native[1],
                left_counted=counted[0],right_counted=counted[1]))
        try:
            result,_=measured_episode(model,record['seed'],record['scenario'],env=env,on_step=observe)
        finally:
            env.close()
        if prior is not None:
            assert len(telemetry)==len(prior)
            assert np.isclose(result['total_return'],record['total_return'],rtol=0,atol=1e-10)
        if version=='contact-v1':
            assert mismatches==count_mismatches==0
            assert result['pad_success']==result['physical_pad_success']
        relative=Path('traces')/version/spec['name']/record['scenario']/f'{record["seed"]}.csv.gz'
        target=Path(output)/relative; target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('wb') as stream:
            with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as compressed:
                with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as text:
                    writer=csv.DictWriter(text,fieldnames=list(telemetry[0]))
                    writer.writeheader(); writer.writerows(telemetry)
        rows.append(dict(policy=spec['name'],group=spec['group'],training_seed=spec['training_seed'],
            trace_file=relative.as_posix(),mismatch_frames=mismatches,count_mismatch_frames=count_mismatches,
            legacy_replay_checked=version=='legacy-v3',**result))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference',type=Path,default=ARTIFACTS_DIR/'p1a_diagnosis_v1')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.workers<1:
        parser.error('workers must be positive')
    protocol=json.loads((args.reference/'protocol.json').read_text())
    if any(seed<90000 for seed in protocol['episode_seeds']):
        parser.error('This correctness audit requires developer seeds >=90000')
    for spec in protocol['models']:
        assert hashlib.sha256((ROOT/spec['model_relative_to_repo']).read_bytes()).hexdigest()==spec['model_sha256']
    args.output.mkdir(parents=True,exist_ok=False)
    record_provenance(args.output,sources=[*sorted((ROOT/'lunarlander').glob('*.py')),Path(__file__)])
    config=dict(purpose='Contact correctness and legacy compatibility; no retraining or efficacy claim',
        versions=['legacy-v3','contact-v1'],reference_protocol_sha256=hashlib.sha256((args.reference/'protocol.json').read_bytes()).hexdigest(),
        episode_seeds=protocol['episode_seeds'],scenarios=protocol['scenarios'],models=protocol['models'])
    (args.output/'protocol.json').write_text(json.dumps(config,indent=2))
    tasks=[(spec,version,str(args.reference),str(args.output)) for version in config['versions'] for spec in config['models']]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(check_model,tasks):
            rows.extend(batch); save_csv(args.output/'episodes.csv',rows)
            print(json.dumps(dict(policy=batch[0]['policy'],environment_version=batch[0]['environment_version'],collected=len(rows))),flush=True)
    data=pd.DataFrame(rows); expected=len(config['models'])*len(config['episode_seeds'])*len(config['scenarios'])*2
    assert len(data)==expected and not data.duplicated(['policy','environment_version','scenario','seed']).any()
    summary=[]
    for (version,scenario),part in data.groupby(['environment_version','scenario']):
        summary.append(dict(environment_version=version,scenario=scenario,episodes=len(part),frames=int(part.length.sum()),
            mismatch_episodes=int((part.mismatch_frames>0).sum()),mismatch_frames=int(part.mismatch_frames.sum()),
            count_mismatch_frames=int(part.count_mismatch_frames.sum()),
            pad_disagreement_episodes=int((part.pad_success!=part.physical_pad_success).sum()),
            legacy_replay_checked_episodes=int(part.legacy_replay_checked.sum())))
    pd.DataFrame(summary).to_csv(args.output/'summary.csv',index=False)
    hashes={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((args.output/'traces').rglob('*.gz'))}
    corrected=data[data.environment_version=='contact-v1']; legacy=data[data.environment_version=='legacy-v3']
    assert corrected.mismatch_frames.sum()==corrected.count_mismatch_frames.sum()==0
    assert (corrected.pad_success==corrected.physical_pad_success).all()
    assert legacy.legacy_replay_checked.all()
    (args.output/'audit.json').write_text(json.dumps(dict(passed=True,corrected_episodes=len(corrected),
        corrected_frames=int(corrected.length.sum()),corrected_mismatch_frames=0,
        legacy_replayed_episodes=len(legacy),trace_sha256=hashes),indent=2))
    (args.output/'completed.json').write_text(json.dumps(dict(episodes=len(data))))


if __name__=='__main__':
    main()
