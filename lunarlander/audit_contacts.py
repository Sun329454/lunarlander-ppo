"""Shadow Box2D contact audit; never changes observations, reward or success."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import inspect
import importlib.metadata
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from gymnasium.envs.box2d import lunar_lander

from .common import episode, make_env, save_csv
from .paths import ROOT
from .provenance import record_provenance


def ground_contacts(leg,ground):
    return sum(bool(edge.contact.touching) and edge.other==ground for edge in leg.contacts)


def audit_replay(task):
    spec,records,evidence,output=task
    torch.set_num_threads(1)
    path=ROOT/spec['model_relative_to_repo'] if spec.get('model_relative_to_repo') else Path(spec['model'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['model_sha256']:
        raise ValueError('Frozen model changed')
    model=PPO.load(path,device='cpu')
    results=[]
    for original in records:
        prior=pd.read_csv(Path(evidence)/original['trace_file'])
        env=make_env(original['scenario']); contacts=[]
        def observe(environment,row):
            expected=prior.iloc[len(contacts)]
            for key in ('step','action','reward','x','y','vx','vy','angle','left_contact','right_contact'):
                if not np.isclose(row[key],expected[key],rtol=0,atol=1e-12):
                    raise ValueError(f'Replay changed: {spec["name"]}/{original["seed"]}/{row["step"]}/{key}')
            raw=environment.unwrapped
            left,right=[ground_contacts(leg,raw.moon) for leg in raw.legs]
            contacts.append(dict(step=row['step'],left_active_contacts=left,right_active_contacts=right,
                left_flag=int(row['left_contact']),right_flag=int(row['right_contact'])))
        try:
            result,_=episode(model,original['seed'],original['scenario'],env=env,on_step=observe)
        finally:
            env.close()
        if len(contacts)!=len(prior) or not np.isclose(result['total_return'],original['total_return'],rtol=0,atol=1e-10):
            raise ValueError('Replay length/return changed')
        touching=[bool(r['left_active_contacts'] or r['right_active_contacts']) for r in contacts]
        first=next((i+1 for i,t in enumerate(touching) if t),None)
        liftoffs=sum(a and not b for a,b in zip(touching,touching[1:]))
        final=contacts[-1]
        physical_both=bool(final['left_active_contacts'] and final['right_active_contacts'])
        false_negative=sum((r['left_flag']==0 and r['left_active_contacts']>0) or
                           (r['right_flag']==0 and r['right_active_contacts']>0) for r in contacts)
        false_positive=sum((r['left_flag']==1 and r['left_active_contacts']==0) or
                           (r['right_flag']==1 and r['right_active_contacts']==0) for r in contacts)
        relative=Path('contacts')/spec['name']/original['scenario']/f'{original["seed"]}.csv.gz'
        target=Path(output)/relative; target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
                with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(contacts[0]))
                    writer.writeheader(); writer.writerows(contacts)
        results.append(dict(policy=spec['name'],group=spec['group'],training_seed=spec['training_seed'],
            scenario=original['scenario'],seed=original['seed'],length=result['length'],
            success=result['success'],pad_success=result['pad_success'],
            stable_failure_reason=original['stable_failure_reason'],center_in_pad=original['center_in_pad'],
            observed_both_contact=original['both_legs_contact'],physical_both_contact=int(physical_both),
            physical_left_contacts=final['left_active_contacts'],physical_right_contacts=final['right_active_contacts'],
            shadow_pad_success=int(result['success'] and original['center_in_pad'] and physical_both),
            first_physical_contact_step=first,physical_liftoffs=liftoffs,
            observation_liftoffs=original['airborne_after_contact'],
            false_negative_contact_frames=false_negative,false_positive_contact_frames=false_positive,
            replay_matches_original=True,contact_trace=relative.as_posix()))
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--diagnosis',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.workers<1:
        parser.error('workers must be positive')
    if not (args.diagnosis/'completed.json').exists():
        raise ValueError('Diagnostic collection incomplete')
    protocol=json.loads((args.diagnosis/'protocol.json').read_text())
    data=pd.read_csv(args.diagnosis/'episodes.csv')
    args.output.mkdir(parents=True,exist_ok=False)
    record_provenance(args.output)
    env_source=Path(inspect.getsourcefile(lunar_lander))
    (args.output/'gymnasium_lunar_lander.py').write_bytes(env_source.read_bytes())
    distribution=importlib.metadata.distribution('gymnasium')
    for path in distribution.files:
        if str(path).endswith('/licenses/LICENSE'):
            (args.output/'GYMNASIUM_LICENSE').write_bytes(Path(distribution.locate_file(path)).read_bytes())
            break
    metadata=dict(purpose='Read-only measurement audit; shadow criterion does not replace official pad_success',
        source_diagnosis_sha256=hashlib.sha256((args.diagnosis/'episodes.csv').read_bytes()).hexdigest(),
        environment_source_sha256=hashlib.sha256(env_source.read_bytes()).hexdigest(),
        physical_contact='edge.contact.touching and edge.other == raw.moon for each leg',
        no_training=True,no_observation_or_reward_change=True,replay_tolerance=1e-12)
    (args.output/'protocol.json').write_text(json.dumps(metadata,indent=2))
    rows=[]
    tasks=[(spec,data[data.policy==spec['name']].to_dict('records'),str(args.diagnosis),str(args.output))
           for spec in protocol['models']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(audit_replay,tasks):
            rows.extend(batch); save_csv(args.output/'episodes.csv',rows)
            print(json.dumps(dict(policy=batch[0]['policy'],replayed=len(rows))),flush=True)
    if len(rows)!=len(data) or len({(r['policy'],r['scenario'],r['seed']) for r in rows})!=len(data):
        raise ValueError('Incomplete contact audit')
    frame=pd.DataFrame(rows); summaries=[]
    for (group,scenario),part in frame.groupby(['group','scenario']):
        stable_nonpad=part[(part.success==1)&(part.pad_success==0)]
        inside=stable_nonpad[stable_nonpad.center_in_pad==1]
        summaries.append(dict(group=group,scenario=scenario,n=len(part),official_pad_n=int(part.pad_success.sum()),
            shadow_pad_n=int(part.shadow_pad_success.sum()),stable_nonpad_n=len(stable_nonpad),
            centered_missing_flag_n=len(inside),centered_missing_flag_but_physical_both_n=int(inside.physical_both_contact.sum()),
            episodes_with_contact_flag_false_negatives=int((part.false_negative_contact_frames>0).sum()),
            observation_liftoffs_mean=float(part.observation_liftoffs.mean()),
            physical_liftoffs_mean=float(part.physical_liftoffs.mean())))
    pd.DataFrame(summaries).to_csv(args.output/'summary.csv',index=False)
    hashes={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((args.output/'contacts').rglob('*.gz'))}
    (args.output/'audit.json').write_text(json.dumps(dict(passed=True,episodes=len(rows),
        replay_matches_original=True,trace_sha256=hashes),indent=2))
    (args.output/'completed.json').write_text(json.dumps(dict(episodes=len(rows))))


if __name__=='__main__':
    main()
