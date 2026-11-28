"""Produce plain-data input for the editable presentation, from experiment evidence."""
import json
import pandas as pd
from lunarlander.paths import ROOT, RUNS_DIR, RESULTS_DIR, DEMOS_DIR

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    names=['ppo_seed42','ppo_seed43','ppo_seed44','ppo_noentropy_seed42']
    data={'root':str(ROOT),'summary':json.loads((RESULTS_DIR/'summary.json').read_text()),
        'analysis':json.loads((RESULTS_DIR/'analysis.json').read_text()),
        'validation':{n:pd.read_csv(RUNS_DIR/n/'validation.csv').to_dict('records') for n in names},
        'demo':json.loads((DEMOS_DIR/'ppo_seed42_nominal_30000_result.json').read_text())}
    data['frame']=str(DEMOS_DIR/'ppo_seed42_nominal_30000_final.png')
    (RESULTS_DIR/'slides_data.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': main()
