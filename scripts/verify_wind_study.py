"""Audit experimental equality, checkpoint selection, seeds, and stored evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from lunarlander.paths import ROOT, ARTIFACTS_DIR


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(study,source_snapshot=None):
    protocol=json.loads((study/'protocol.json').read_text(encoding='utf-8'))
    environment_version=protocol.get('environment_version','legacy-v3')
    policies=protocol['policies']
    checked=[]
    configs={}
    for spec in policies:
        if spec['kind']!='ppo': continue
        folder=study/'runs'/spec['name']
        config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
        assert config.get('environment_version','legacy-v3')==environment_version
        configs[spec['name']]=config
        completed=json.loads((folder/'completed.json').read_text(encoding='utf-8'))
        assert completed['actual_steps']==protocol['additional_steps_per_run']
        assert completed['total_steps_including_initial']==protocol['total_steps_per_run']
        init=protocol['initialization'][str(spec['training_seed'])]
        assert sha(ROOT/init['path'])==config['initialization']['sha256']==init['sha256']
        for filename,digest in config['source_sha256'].items():
            captured=folder/'source'/'lunarlander'
            source_root=Path(source_snapshot) if source_snapshot is not None else captured if captured.exists() else ROOT/'lunarlander'
            assert sha(source_root/filename)==digest, f'Training source changed: {filename}; supply --source-snapshot for historical code'
        validation=pd.read_csv(folder/'validation.csv')
        assert set(validation.phase)=={'post_update'}
        assert int(validation.iloc[-1].timesteps)==completed['actual_steps']
        assert validation.n_updates.is_monotonic_increasing
        best=json.loads((folder/'best_checkpoint.json').read_text(encoding='utf-8'))
        selected=validation.loc[validation.mean_return.idxmax()]
        assert int(best['timesteps'])==int(selected.timesteps)
        assert abs(best['mean_return']-selected.mean_return)<1e-8
        for _,row in validation.iterrows():
            evidence=pd.read_csv(folder/f'validation_{int(row.timesteps)}_post_update.csv')
            assert len(evidence)==len(protocol['validation']['seeds'])*len(protocol['validation']['scenarios'])
            assert set(evidence.seed)==set(protocol['validation']['seeds'])
            assert abs(evidence.total_return.mean()-row.mean_return)<1e-8
        checked.append(spec['name'])
    equality=['seed','requested_steps','n_envs','n_steps','batch_size','n_epochs','gamma','gae_lambda',
              'learning_rate','clip_range','ent_coef','vf_coef','max_grad_norm','policy','net_arch',
              'activation','initialization','validation_seeds','validation_scenarios','selection',
              'validation_phase','validation_every','normalize_observations','normalize_rewards']
    for seed in protocol['train_seeds']:
        a,b=configs[f'control_seed{seed}'],configs[f'dr_seed{seed}']
        for key in equality:
            assert a[key]==b[key],f'Unequal paired setting: {key}'
        assert a['domain']=='nominal' and b['domain']=='randomized'
    evaluation=study/'evaluation'
    test_config=json.loads((evaluation/'config.json').read_text(encoding='utf-8'))
    assert test_config.get('environment_version','legacy-v3')==environment_version
    assert test_config['protocol_sha256']==sha(study/'protocol.json')
    assert test_config['seed_start']==protocol['final_test']['seed_start']
    assert test_config['episodes_per_policy_scenario']==protocol['final_test']['episodes_per_policy_scenario']
    for spec in test_config['policies']:
        if spec['kind']=='ppo':
            assert sha(ROOT/spec['model'])==spec['model_sha256']
    rows=pd.read_csv(evaluation/'episodes.csv')
    assert not rows.duplicated(['policy','scenario','seed']).any()
    assert set(rows.policy)=={spec['name'] for spec in policies}
    assert set(rows.scenario)==set(protocol['final_test']['scenarios'])
    start=protocol['final_test']['seed_start']; n=protocol['final_test']['episodes_per_policy_scenario']
    for _,group in rows.groupby(['policy','scenario']):
        assert set(group.seed)==set(range(start,start+n))
    assert not set(rows.seed).intersection(protocol['validation']['seeds'])
    assert (rows.pad_success<=rows.success).all()
    assert ((rows.outcome=='pad_landing')==rows.pad_success.astype(bool)).all()
    assert not ((rows.success==1)&((rows.crashed==1)|(rows.out_of_bounds==1))).any()
    assert (abs(rows.fuel_penalty-(.3*rows.main_steps+.03*rows.side_steps))<1e-8).all()
    result=dict(passed=True,training_runs=checked,evaluated_episodes=len(rows),
                policy_scenario_groups=rows.groupby(['policy','scenario']).ngroups,
                protocol_sha256=sha(study/'protocol.json'),episodes_sha256=sha(evaluation/'episodes.csv'),
                checks=['paired initialization/budget/algorithm','training source hashes','post-update final validation',
                        'validation-only checkpoint selection','complete independent test matrix','metric consistency'])
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,default=ARTIFACTS_DIR/'wind_study_v1')
    parser.add_argument('--source-snapshot',type=Path,help='Archived lunarlander source directory for historical runs')
    parser.add_argument('--output',type=Path,help='Optional new JSON file; default is read-only stdout')
    args=parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    result=verify(args.study,args.source_snapshot)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as stream:
            stream.write(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
