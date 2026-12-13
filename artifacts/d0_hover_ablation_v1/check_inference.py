"""Compare frozen actors at every decision on an independent strong-wind replay."""
import json
import warnings
import numpy as np
import torch
from experiment import ROOT, MODELS, ARMS, pipeline, Probe, load
from lunarlander.study_probe import WINDOW_MASK

def checked(model, stats):
    weights = [(m.weight.detach().numpy().T.copy(),m.bias.detach().numpy().copy())
               for m in [*model.policy.mlp_extractor.policy_net,model.policy.action_net]
               if isinstance(m,torch.nn.Linear)]
    def predict(obs):
        x = obs
        assert np.isfinite(x).all()
        for w,b in weights[:-1]:
            pre = x@w+b
            assert np.isfinite(pre).all()
            x = np.tanh(pre)
        logits = x@weights[-1][0]+weights[-1][1]
        assert np.isfinite(logits).all()
        a = int(np.argmax(logits))
        ref = int(model.predict(obs,deterministic=True)[0])
        stats['decisions'] += 1
        stats['disagreements'] += int(a != ref)
        return a
    return predict

if __name__ == '__main__':
    torch.set_num_threads(1)
    stats = dict(decisions=0,disagreements=0)
    with warnings.catch_warnings(record=True) as warnings_seen:
        warnings.simplefilter('once', RuntimeWarning)
        for arm in ARMS:
            for s in MODELS:
                prefix,window,last = [checked(load(pipeline.stage_model(ROOT/arm,s,stage)),stats)
                                      for stage in ['06_attitude','07_window','08_landing']]
                env = Probe('D0',prefix,window,grid=(20,2))
                try:
                    obs,_=env.reset(seed=927990)
                    for step in range(1000):
                        a=last(obs) if env.phase==2 else 0
                        obs,_,term,trunc,_=env.step(a)
                        if term or trunc:break
                finally:env.close()
        stats['warnings']=sorted(set(str(w.message) for w in warnings_seen))
    (ROOT/'inference_audit.json').write_text(json.dumps(stats,indent=2))
    print(stats)
