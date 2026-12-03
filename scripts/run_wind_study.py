"""Pre-specified paired continuation experiment; preserve the original baseline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from lunarlander.paths import ROOT, RUNS_DIR, ARTIFACTS_DIR
from lunarlander.randomization import DR_CONFIG
from lunarlander.common import SCENARIOS
from lunarlander.contact_env import ENVIRONMENT_VERSIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ARTIFACTS_DIR/'wind_study_v1')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--environment-version',choices=ENVIRONMENT_VERSIONS,default='contact-v1')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(f'Refusing to overwrite study: {root}')
    initial = {seed: RUNS_DIR/f'ppo_seed{seed}'/'final_model.zip' for seed in (42,43,44)}
    for path in initial.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    scenarios = ['nominal','wind', *[f'wind_only_{w}' for w in (5,10,15,20)],
                 *[f'turbulence_only_{t:g}' for t in (.5,1,1.5,2)], 'combined_20_2']
    policies = [{'name':'heuristic','kind':'heuristic','group':'heuristic','training_seed':None}]
    jobs = []
    for seed in (42,43,44):
        for group, domain in [('control','nominal'),('dr','randomized')]:
            name = f'{group}_seed{seed}'
            folder = root/'runs'/name
            policies.append(dict(name=name,kind='ppo',group=group,training_seed=seed,
                                 model=(folder/'best_model.zip').relative_to(ROOT).as_posix()
                                 if folder.is_relative_to(ROOT) else str(folder/'best_model.zip')))
            jobs.append((seed,domain,folder,initial[seed]))
    protocol = dict(version=1,environment_version=args.environment_version,
        design='paired continuation from identical pretrained weights and optimizer state',
        train_seeds=[42,43,44], initial_steps=1048576, additional_steps_per_run=1048576,
        total_steps_per_run=2097152, initialization={str(s):dict(path=p.relative_to(ROOT).as_posix(),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for s,p in initial.items()},
        domain_randomization=DR_CONFIG, reward='original Gymnasium reward; no shaping',
        validation=dict(scenarios=['nominal','wind'],seeds=list(range(11000,11010)),
                        every=65536,phase='post_update',selection='maximum equally weighted mean original return; first wins ties'),
        final_test=dict(scenarios={s:SCENARIOS[s] for s in scenarios},
                        seed_start=40000,episodes_per_policy_scenario=100,
                        selection='no checkpoint or hyperparameter selection using final test'),
        primary_outcome='pad_success in wind (15,1.5)',
        secondary=['nominal pad_success','original return','exclusive outcome','engine cost proxy',
                   'wind-only/turbulence-only strength curves','first-contact state'],
        policies=policies)
    root.mkdir(parents=True)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    def run(job):
        seed,domain,folder,path=job
        folder.mkdir(parents=True)
        with (folder/'stdout.log').open('w',encoding='utf-8') as out, (folder/'stderr.log').open('w',encoding='utf-8') as err:
            command=[sys.executable,'-u','-m','lunarlander.train','--seed',str(seed),
                '--reward-version','original','--selection','return',
                '--domain',domain,'--run-dir',str(folder),'--init-model',str(path),
                '--steps','1048576','--validation-scenarios','nominal','wind',
                '--validation-seed-start','11000']
            command.extend(['--environment-version',args.environment_version])
            print(f'Starting {folder.name}',flush=True)
            proc=subprocess.run(command,cwd=ROOT,stdout=out,stderr=err)
        if (folder/'stderr.log').stat().st_size==0:
            (folder/'stderr.log').unlink()
        print(f'Finished {folder.name}: exit={proc.returncode}',flush=True)
        return proc.returncode
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        codes=list(pool.map(run,jobs))
    return int(any(codes))


if __name__=='__main__':
    raise SystemExit(main())
