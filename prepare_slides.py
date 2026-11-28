"""Produce plain-data input for the editable presentation, from experiment evidence."""
import json
import pandas as pd
from common import ROOT

def main():
    names=['ppo_seed42','ppo_seed43','ppo_seed44','ppo_noentropy_seed42']
    data={'root':str(ROOT),'summary':json.loads((ROOT/'results'/'summary.json').read_text()),
        'analysis':json.loads((ROOT/'results'/'analysis.json').read_text()),
        'validation':{n:pd.read_csv(ROOT/'runs'/n/'validation.csv').to_dict('records') for n in names},
        'demo':json.loads((ROOT/'demo'/'ppo_seed42_nominal_30000_result.json').read_text())}
    data['frame']=str(ROOT/'demo'/'ppo_seed42_nominal_30000_final.png')
    (ROOT/'results'/'slides_data.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': main()
