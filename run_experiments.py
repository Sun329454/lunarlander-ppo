"""Run the preregistered experiment matrix; keeps child processes attached."""
import subprocess
import sys
from common import ROOT

jobs=[]
for seed, entropy, name in [(42,.01,'ppo_seed42'),(43,.01,'ppo_seed43'),(44,.01,'ppo_seed44'),(42,0.,'ppo_noentropy_seed42')]:
    out=(ROOT/f'{name}.log').open('w',encoding='utf-8')
    err=(ROOT/f'{name}.err').open('w',encoding='utf-8')
    proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'train.py'),'--seed',str(seed),'--entropy',str(entropy),'--name',name],stdout=out,stderr=err,cwd=ROOT)
    jobs.append((name,proc,out,err))
    print(f'Started {name}, PID {proc.pid}',flush=True)
codes=[]
for name,proc,out,err in jobs:
    code=proc.wait(); codes.append(code); out.close(); err.close()
    print(f'Finished {name}: exit {code}',flush=True)
raise SystemExit(int(any(codes)))
