"""Read progress without importing the training stack."""
import json
from pathlib import Path
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'formal'
if not (root/'protocol.json').exists():
    print('Not initialized');raise SystemExit
p=json.loads((root/'protocol.json').read_text());stages=p['stages']
for seed in p['training_seeds']:
    done=[s['name'] for s in stages if (root/f'seed{seed}'/s['name']/'completed.json').exists()]
    active=next((s['name'] for s in stages if s['name'] not in done),'training complete')
    state='queued' if not (root/f'seed{seed}').exists() else active
    print(f'{seed}: {len(done)}/{len(stages)} completed, {state}')
for f in ['training_audit.json','evaluation_completed.json','controls/test_completed.json','controls/report_completed.json']:
    print(f'{f}: {"complete" if (root/f).exists() else "pending"}')
