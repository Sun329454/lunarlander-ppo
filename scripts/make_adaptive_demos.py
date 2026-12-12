"""Fixed-seed, real-time paired videos; rendered episodes checked headlessly."""
import argparse
import json
import os
from pathlib import Path
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from lunarlander.contact_env import FRICTION_ENV_ID
from lunarlander.compare import compose
from lunarlander.demo import font
from lunarlander.landing import landing_state
from lunarlander.study_adaptive import controller, model_path, run, PRIOR, FRESH
from lunarlander.study_probe import Probe, actor, components, load, sha


def record(out, cohort, model_seed, ep, grid, spec, fresh_root=FRESH):
    policy=actor(load(model_path(cohort,model_seed,fresh_root)))
    args=components(model_seed) if cohort=='historical' else None
    env=(Probe('D0',*args,grid=grid,render_mode='rgb_array') if args else
         gym.make(FRICTION_ENV_ID,continuous=False,enable_wind=bool(any(grid)),
                  wind_power=grid[0],turbulence_power=grid[1],render_mode='rgb_array'))
    ctrl=controller(spec,dict(np.load(PRIOR/'estimator.npz')))
    obs,_=env.reset(seed=ep); contact=False;fuel=0.;trace=[]
    label='冻结 PPO' if spec['name']=='D0' else '同一 PPO＋补偿'
    writer=imageio.get_writer(out/f'{spec["name"]}.mp4',fps=25,codec='libx264',macro_block_size=1)
    try:
        for step in range(1,1001):
            active=env.phase==2 if args else obs[1]<=.45
            nominal=policy(obs) if active or not args else 0
            action=ctrl.command(obs,policy) if ctrl and active and not contact else nominal
            nxt,reward,t,tr,info=env.step(action)
            if ctrl and active and not contact:ctrl.update(obs,action,nxt,terminated=t,truncated=tr)
            contact |= bool(any(nxt[6:8]))
            fuel=env.combo_fuel if args else fuel+.3*(action==2)+.03*(action in (1,3))
            obs=nxt
            trace.append(dict(step=step,x=float(obs[0]),y=float(obs[1]),vx=float(obs[2]),vy=float(obs[3]),
                              theta=float(obs[4]),omega=float(obs[5]),left=int(obs[6]),right=int(obs[7]),
                              action=action,fuel=fuel))
            if step%2==0 or t or tr:
                canvas=Image.new('RGB',(600,556),'white');canvas.paste(Image.fromarray(env.render()),(0,42))
                draw=ImageDraw.Draw(canvas);draw.text((12,8),label,font=font(23,True),fill='black')
                text=[f'W={grid[0]}  T={grid[1]}  seed={ep}  t={step/50:.2f}s',
                      f'x={obs[0]:+.3f}  vx={obs[2]:+.3f}  angle={np.degrees(obs[4]):+.1f} deg',
                      f'action={action}  fuel={fuel:.2f}  contact={int(contact)}',
                      f'compensation={bool(ctrl and active and not contact)}']
                for i,line in enumerate(text):draw.text((12,446+24*i),line,font=font(17),fill='black')
                writer.append_data(np.asarray(canvas))
            if t or tr:break
        state=landing_state(env.unwrapped,obs,t,tr)
        result=dict(success=int(state['physical_pad_success']),timeout=int(tr),fuel=fuel,steps=step)
        draw.rectangle((0,518,600,556),fill='white')
        draw.text((12,524),f'final target success={bool(result["success"])}  timeout={bool(tr)}',font=font(17),fill='black')
        canvas.save(out/f'{spec["name"]}_final.png')
        for _ in range(25):writer.append_data(np.asarray(canvas))
    finally:
        writer.close();env.close()
    pd.DataFrame(trace).to_csv(out/f'{spec["name"]}_trace.csv',index=False)
    headless=run((cohort,model_seed,spec,ep,1,[grid],fresh_root))[0]
    for key in ('success','timeout','steps'):
        if result[key]!=headless[key]:raise ValueError(f'Rendering changed {key}')
    if abs(result['fuel']-headless['fuel'])>1e-9:raise ValueError('Rendering changed fuel')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True)
    p.add_argument('--output',type=Path,help='New video directory; defaults to STUDY/demos')
    p.add_argument('--fresh-root',type=Path,default=FRESH)
    a=p.parse_args()
    torch.set_num_threads(1)
    plan=json.loads((a.study/'demo_plan.json').read_text());selected=json.loads((a.study/'selected.json').read_text())['selected']
    out=a.output or a.study/'demos';out.mkdir(parents=True,exist_ok=False)
    cards=[]
    for cohort in ('historical','fresh'):
        for grid in plan['scenes' if cohort=='historical' else 'fresh_scenes']:
            seed=plan['historical_model' if cohort=='historical' else 'fresh_model']
            stem=f'{cohort}_{grid[0]}_{grid[1]}';folder=out/stem;folder.mkdir()
            specs=[dict(name='D0',kind='none',config={}),{**selected,'name':'selected'}]
            results=[record(folder,cohort,seed,plan['episode_seed'],grid,s,a.fresh_root) for s in specs]
            title=('原有模型' if cohort=='historical' else '从头训练模型')+f'：风力 {grid[0]} / 湍流 {grid[1]}'
            compose(folder/'D0.mp4',folder/'selected.mp4',folder/'comparison.mp4',title)
            (folder/'comparison.json').write_text(json.dumps(dict(cohort=cohort,model=seed,seed=plan['episode_seed'],
                grid=grid,selected=selected,model_sha=sha(model_path(cohort,seed,a.fresh_root)),results=results,
                selection=plan['selection'],rendered_matches_headless=True),indent=2),encoding='utf-8')
            cards.append(f'<h2>{title}</h2><video controls preload="metadata" style="width:100%" src="{stem}/comparison.mp4"></video>')
    (out/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>抗风补偿对照</title>'
        '<body style="font-family:Arial,SimHei,sans-serif;color:black;max-width:1200px;margin:24px auto">'
        '<h1>冻结 PPO 与在线补偿</h1><p>相同模型与环境种子；种子在最终测试前固定，未按结果选片。'
        '左右同时开始，先结束的一侧停留在最后一帧。显示模拟时间，没有变速。每个录制结果均与无渲染运行核对。</p>'
        +''.join(cards)+f'<p><a href="{Path(os.path.relpath(a.study/"report.md",out)).as_posix()}">完整实验与采用结论</a></p></body></html>',encoding='utf-8')


if __name__=='__main__':main()
