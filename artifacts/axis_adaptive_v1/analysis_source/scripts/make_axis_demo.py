"""Record the protocol's preselected paired episode, including unsuccessful runs."""
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch

from lunarlander.axis_adaptive import AxisCompensator, AxisConfig
from lunarlander.compare import compose
from lunarlander.demo import frame_with_telemetry
from lunarlander.landing import landing_state
from lunarlander.study_axis_adaptive import run, verify
from lunarlander.study_adaptive import PRIOR, model_path
from lunarlander.study_probe import Probe, actor, components, load, sha


def record(out, protocol, spec):
    plan=protocol['demo'];model=plan['model'];seed=plan['seed'];grid=plan['grid']
    policy=actor(load(model_path('historical',model)))
    env=Probe('D0',*components(model),grid=grid,render_mode='rgb_array')
    ctrl=AxisCompensator(dict(np.load(PRIOR/'estimator.npz')),protocol['base_config'],AxisConfig(**spec['config']))
    obs,_=env.reset(seed=seed);contacted=False;trace=[];total=0.
    label='原有双通道补偿' if spec['name']=='reference' else '验证集选定的分通道候选'
    writer=imageio.get_writer(str(out/f'{spec["name"]}.mp4'),fps=25,codec='libx264',macro_block_size=1)
    try:
        for step in range(1,1001):
            active=env.phase==2
            action=ctrl.command(obs,policy) if active and not contacted else (policy(obs) if active else 0)
            nxt,reward,term,trunc,_=env.step(action);total+=reward
            if active and not contacted:ctrl.update(obs,action,nxt,terminated=term,truncated=trunc)
            contacted |= bool(any(nxt[6:8]));obs=nxt
            row=dict(step=step,x=float(obs[0]),y=float(obs[1]),vx=float(obs[2]),vy=float(obs[3]),
                angle=float(obs[4]),angular_velocity=float(obs[5]),left_contact=int(obs[6]),
                right_contact=int(obs[7]),action=action,cumulative_return=total)
            trace.append(row)
            state=landing_state(env.unwrapped,obs,term,trunc) if term or trunc else None
            if step%2==0 or state:
                outcome=('SUCCESS' if state['physical_pad_success'] else 'TIMEOUT' if trunc and not term else 'FAILURE') if state else None
                canvas=frame_with_telemetry(env,row,label,f'W={grid[0]},T={grid[1]}',seed,outcome=outcome)
                writer.append_data(np.asarray(canvas))
            if state:break
        result=dict(success=state['physical_pad_success'],timeout=int(trunc and not term),fuel=env.combo_fuel,steps=step)
        canvas.save(out/f'{spec["name"]}_final.png')
        for _ in range(25):writer.append_data(np.asarray(canvas))
    finally:
        writer.close();env.close()
    pd.DataFrame(trace).to_csv(out/f'{spec["name"]}_trace.csv',index=False)
    check=run(('historical',model,spec,protocol['base_config'],seed,1,[grid]))[0]
    for k in ('success','timeout','fuel','steps'):
        if not np.isclose(result[k],check[k],rtol=0,atol=1e-9):
            raise ValueError(f'Rendered/headless mismatch: {k}')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True)
    p.add_argument('--output',type=Path,help='New directory, default STUDY/demo')
    a=p.parse_args();torch.set_num_threads(1)
    protocol=verify(a.study);lock=json.loads((a.study/'selected.json').read_text())
    if sha(a.study/'protocol.json')!=lock['protocol_sha'] or sha(a.study/'validation.csv')!=lock['validation_sha']:
        raise ValueError('Locked selection changed')
    out=a.output or a.study/'demo';out.mkdir(parents=True,exist_ok=False)
    specs=[protocol['candidates'][0],{**lock['selected'],'name':'candidate'}]
    results=[record(out,protocol,spec) for spec in specs]
    compose(out/'reference.mp4',out/'candidate.mp4',out/'comparison.mp4','同一模型与初始条件下的补偿对照')
    meta=dict(plan=protocol['demo'],selected=lock['selected'],results=results,rendered_matches_headless=True,
              source_sha256=sha(Path(__file__)),playback='25 fps; 50 Hz physics sampled every 2 steps; completed side holds last frame')
    (out/'comparison.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>分通道补偿对照</title>'
        '<body style="font-family:Arial,SimHei,sans-serif;color:black;max-width:1200px;margin:24px auto">'
        '<h1>分通道补偿对照</h1><p>模型 42，种子 620000，风力 20、湍流 2。示例在最终测试前固定，不按成败挑选。'
        '左右同时开始，先结束的一侧停在最后一帧；视频不能代替完整测试成绩。</p>'
        '<video controls preload="metadata" style="width:100%" src="comparison.mp4"></video>'
        '</body></html>',encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False))


if __name__=='__main__':main()
