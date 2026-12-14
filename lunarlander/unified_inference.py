"""Compare actual trajectory actions from NumPy inference with PyTorch."""
import warnings
from pathlib import Path
import numpy as np
import torch
from . import study_unified as u
from .study_probe import load
from .unified_policy import actor

def audit_inference(out):
    torch.set_num_threads(1);p=u.verify(out);rows=[]
    for seed in p['training_seeds']:
        for spec in p['stages']:
            if spec['kind']=='window':continue
            model=load(u.model_path(out,seed,spec['name']));predict=actor(model)
            env,_=u.runtime(out,seed,spec,(20,2),'friction-v1');count=0
            caught=[]
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',RuntimeWarning)
                    for ep in range(p['banks']['validation']['start'],p['banks']['validation']['start']+2):
                        obs,_=env.reset(seed=ep)
                        for step in range(1,1001):
                            a=predict(obs);t=int(model.predict(obs,deterministic=True)[0])
                            if a!=t:raise ValueError(f'Inference action mismatch seed={seed} stage={spec["name"]} ep={ep} step={step}')
                            count+=1;obs,_,term,trunc,_=env.step(a)
                            if term or trunc:break
            finally:env.close()
            rows.append(dict(model=seed,version=spec['name'],checked_decisions=count,action_mismatches=0,runtime_warnings=len(caught)))
    u.write(Path(out)/'inference_audit.json',dict(passed=True,rows=rows,total_decisions=sum(x['checked_decisions'] for x in rows),note='Runtime warnings retained in audit counts. Nonfinite inputs, hidden states or logits stop inference.'))
