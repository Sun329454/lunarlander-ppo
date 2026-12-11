"""Read-only progress view for the complete training study."""
import argparse
import json
from pathlib import Path
import pandas as pd


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,required=True)
    args=parser.parse_args();out=args.study;p=read(out/'protocol.json');rows=[];total=0
    for seed in p['training_seeds']:
        done_steps=0;current='not started';current_steps=0;last_nominal=None
        for spec in p['stages']:
            folder=out/f'seed{seed}'/spec['name']
            if (folder/'completed.json').exists():
                done_steps+=read(folder/'completed.json')['actual_steps'];current=spec['name']+' done'
                current_steps=spec['steps'];continue
            if folder.exists():
                current=spec['name']
                try:
                    frame=pd.read_csv(folder/'progress.csv')
                    current_steps=int(frame.iloc[-1]['time/total_timesteps'])
                except (OSError,pd.errors.EmptyDataError,pd.errors.ParserError,IndexError,KeyError):current_steps=0
                done_steps+=current_steps
                best=folder/'best_checkpoint.json'
                if best.exists():last_nominal=read(best).get('nominal_physical_pad')
            break
        total+=done_steps
        rows.append(dict(seed=seed,stage=current,stage_steps=current_steps,total_steps=done_steps,
                         training_percent=round(100*done_steps/p['steps_per_seed'],1),best_nominal_validation=last_nominal))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Total: {total:,}/{p["steps_per_seed"]*len(p["training_seeds"]):,} training steps')
    for name in ('train_audit.json','calibrate_audit.json','evaluation_completed.json','summary.json'):
        if (out/name).exists():print('Completed:',name)


if __name__=='__main__':main()
