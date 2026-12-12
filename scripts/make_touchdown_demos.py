"""Outcome-selected diagnostic replays, explicitly not improvement evidence."""
import argparse
import json
from pathlib import Path
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image,ImageDraw

from lunarlander.contact_env import FRICTION_ENV_ID
from lunarlander.demo import font
from lunarlander.study_adaptive import PRIOR,model_path
from lunarlander.study_axis_adaptive import verify
from lunarlander.study_probe import actor,load
from lunarlander.touchdown_diagnostic import replay_one
from lunarlander.paths import ROOT
from lunarlander.study_probe import sha


def source_study(protocol, source=None):
    """Resolve the packaged study, not the original machine's absolute path."""
    source = Path(source) if source is not None else ROOT/'artifacts/axis_adaptive_v1'
    for name, digest in protocol['source_hashes'].items():
        if sha(source/name) != digest:
            raise ValueError(f'Changed diagnostic input: {name}')
    return source


def record(out,case,base,spec):
    env=gym.make(FRICTION_ENV_ID,continuous=False,enable_wind=True,wind_power=20,turbulence_power=2,render_mode='rgb_array')
    labels={'body_collision':'触地后机身碰撞','stable_outside':'脚点入台但机身停在平台外','timeout':'双脚接地后仍未自然停稳'}
    title=labels[case['category']]
    folder=out/case['category'];folder.mkdir()
    writer=imageio.get_writer(str(folder/'replay.mp4'),fps=25,codec='libx264',macro_block_size=1)
    frames={}
    def render(environment,row,first_step,term,trunc):
        step=row['step'];relative=None if first_step is None else (step-first_step)/50
        capture=first_step is not None and step in (first_step,first_step+5,first_step+10)
        if step%2 and not(term or trunc or capture):return
        canvas=Image.new('RGB',(600,610),'white');canvas.paste(Image.fromarray(environment.render()),(0,40))
        draw=ImageDraw.Draw(canvas);draw.text((12,7),title,font=font(22,True),fill='black')
        lines=[f'model={case["model"]}   seed={case["seed"]}   t={step/50:.2f}s',
            f'first touch: {"not yet" if relative is None else f"{relative:+.2f}s"}   action={row["action"]}',
            f'vx={row["vx"]:+.3f}  vy={row["vy"]:+.3f}  angle={np.degrees(row["theta"]):+.1f} deg',
            f'omega={row["omega"]:+.3f} rad/s  feet=({row["left"]},{row["right"]})',
            f'center in pad={bool(row["center_in_pad"])}   body collision={bool(row["crashed"])}',
            f'terminated={bool(term)}  timeout={bool(trunc and not term)}']
        for i,line in enumerate(lines):draw.text((12,446+23*i),line,font=font(16),fill='black')
        if step%2==0 or term or trunc:writer.append_data(np.asarray(canvas))
        if capture:
            key=f'touch_plus_{step-first_step:02d}';canvas.save(folder/f'{key}.png');frames[key]=step
        if term or trunc:
            canvas.save(folder/'final.png')
            for _ in range(25):writer.append_data(np.asarray(canvas))
    try:
        result,trace=replay_one(env,actor(load(model_path('fresh',case['model']))),None,
            dict(np.load(PRIOR/'estimator.npz')),base['base_config'],spec,case['seed'],render_callback=render)
    finally:
        writer.close();env.close()
    for key in ('success','timeout','fuel','steps','first_step'):
        if not np.isclose(result[key],case[key],atol=1e-8,rtol=0):raise ValueError(f'Render changed {key}')
    if result['outcome']!=case['category']:raise ValueError('Rendered outcome changed')
    (folder/'result.json').write_text(json.dumps(dict(case=case,result=result,frames=frames,rendered_matches_headless=True),indent=2),encoding='utf-8')
    return f'<h2>{title}</h2><p>模型 {case["model"]}，种子 {case["seed"]}；首触 {case["first_step"]/50:.2f} 秒。</p><video controls preload="metadata" style="width:600px;max-width:100%" src="{case["category"]}/replay.mp4"></video>'


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True)
    p.add_argument('--source-study',type=Path,help='Override the packaged axis study; original input hashes must match')
    a=p.parse_args()
    protocol=json.loads((a.study/'protocol.json').read_text());source=source_study(protocol,a.source_study)
    base=verify(source);lock=json.loads((source/'selected.json').read_text())
    spec=dict(lock['selected'],name='candidate');cases=json.loads((a.study/'cases.json').read_text())
    torch.set_num_threads(1);out=a.study/'demos';out.mkdir(exist_ok=False)
    cards=[record(out,c,base,spec) for c in cases]
    (out/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>触地失败诊断</title>'
        '<body style="font-family:Arial,SimHei,sans-serif;color:black;max-width:900px;margin:24px auto">'
        '<h1>触地失败诊断</h1><p>强组合风，当前仅横向力补偿。案例按失败类型事后选择，只用于观察机制；不是随机展示，不能代表平均表现。'
        '每段视频均与原无画面回放核对，原速播放。脚点入台与机身中心入台分别显示。</p>'
        +''.join(cards)+'<p><a href="../report.md">完整统计与限制</a></p></body></html>',encoding='utf-8')
    print('Three diagnostic videos match their original headless episodes.')


if __name__=='__main__':main()
