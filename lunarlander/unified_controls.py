"""Run new per-model calibration and the pinned 11-arm control benchmark."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from . import study_unified as u

def calibrate(job):
    import numpy as np,pandas as pd,torch
    from . import study_full_pipeline as f
    out,seed=job;p=u.verify(out);torch.set_num_threads(1)
    folder=Path(out)/f'seed{seed}'/'calibration'
    if (folder/'completed.json').exists():
        if u.read(folder/'completed.json')['sha256']!=u.sha(folder/'estimator.npz'):raise ValueError('Changed calibration')
        return
    folder.mkdir(exist_ok=False)
    # The historical collector now reads only this run's seed-local final models.
    from .unified_policy import actor
    f.stage_model=u.model_path
    f.actor=actor
    c=p['banks'];train,coverage=f.collect_calibration(out,seed,c['calibration']['start'],c['calibration']['count'],p['grid'])
    calm=[(x,y) for w,t,x,y,_ in train if w==t==0]
    if not calm:raise ValueError('No calm calibration windows')
    dynamics=np.linalg.lstsq(np.concatenate([x for x,y in calm]),np.concatenate([y for x,y in calm]),rcond=1e-7)[0]
    X=np.asarray([np.r_[1.,np.mean(y-x@dynamics,axis=0)] for w,t,x,y,z in train]);Y=np.asarray([z.mean(axis=0) for w,t,x,y,z in train])
    scale=np.linalg.lstsq(X,Y,rcond=None)[0]
    np.savez(folder/'estimator.npz',dynamics=dynamics,scale=scale)
    pd.DataFrame(coverage).to_csv(folder/'training_coverage.csv',index=False)
    val,vc=f.collect_calibration(out,seed,c['calibration_validation']['start'],c['calibration_validation']['count'],p['grid'])
    rows=[]
    for w,t,x,y,z in val:
        est=np.clip(np.r_[1.,np.mean(y-x@dynamics,axis=0)]@scale,[-20,-2],[20,2])
        rows.append(dict(wind=w,turb=t,force_true=z[:,0].mean(),force_est=est[0],torque_true=z[:,1].mean(),torque_est=est[1]))
    pd.DataFrame(rows).to_csv(folder/'validation.csv',index=False)
    u.write(folder/'completed.json',dict(sha256=u.sha(folder/'estimator.npz'),training_windows=len(train),validation_windows=len(val)))

def run(out,workers):
    from . import unified_benchmark as b
    p=u.verify(out)
    with ProcessPoolExecutor(workers) as pool:list(pool.map(calibrate,[(str(out),s) for s in p['training_seeds']]))
    control=Path(out)/'controls'
    if not control.exists():b.initialize(control,out)
    with ProcessPoolExecutor(workers) as pool:list(pool.map(b.fit_seed,[(str(control),s) for s in p['training_seeds']]))
    if not (control/'shared_basis/completed.json').exists():b.fit_shared(control)
    b.evaluate(control,'validation',workers)
    b.evaluate(control,'test',workers)
    from .unified_control_report import report
    report(control,p['bootstrap'])
