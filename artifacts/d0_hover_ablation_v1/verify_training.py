"""Verify exact paired stage ancestry and budgets before interpreting the test."""
from experiment import ARMS, MODELS, PROTOCOL, ROOT, SOURCE, pipeline

rows = []
for s in MODELS:
    for arm,reward in ARMS.items():
        base = ROOT/arm/f'seed{s}'
        for i in range(4,8):
            stage = PROTOCOL['stages'][i]['name']
            folder = base/stage
            cfg = pipeline.read(folder/'config.json')
            done = pipeline.read(folder/'completed.json')
            parent = (SOURCE/f'seed{s}/transitions/hover_initial.zip' if i==4
                      else pipeline.parent_for(ROOT/arm,s,i))
            assert pipeline.sha(parent)==cfg['initialization']['sha256']
            assert done['actual_steps']==cfg['requested_steps']==262144
            assert cfg['seed']==s
            if i==4:
                assert cfg['reward_version']==reward
                assert cfg['wind_distribution']=='focused-v1'
            for name in ('best','final'):
                assert pipeline.sha(folder/f'{name}_model.zip')==done[f'{name}_sha256']
            rows.append(dict(model=s,arm=arm,stage=stage,steps=done['actual_steps'],parent=pipeline.sha(parent),best=done['best_sha256'],final=done['final_sha256']))
        change=pipeline.read(base/'transitions/window_initial.json')
        assert change['source_sha']==pipeline.sha(base/'06_attitude/best_model.zip')
        assert change['expanded_sha']==pipeline.sha(base/'transitions/window_initial.zip')
import pandas as pd
pd.DataFrame(rows).to_csv(ROOT/'training_audit.csv',index=False)
print(len(rows),'stages;',sum(r['steps'] for r in rows),'steps')
