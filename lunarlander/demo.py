"""Interactive or recorded demonstration with state/action telemetry."""
import argparse
import json
import time
import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from .common import episode, make_env, save_csv
from .paths import RUNS_DIR, DEMOS_DIR

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--policy',default='ppo_seed42')
    p.add_argument('--seed',type=int,default=30000)
    p.add_argument('--scenario',choices=['nominal','wind','noise'],default='nominal')
    p.add_argument('--record',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    policy=a.policy if a.policy in ('random','heuristic') else PPO.load(RUNS_DIR/a.policy/'best_model.zip',device='cpu')
    folder=DEMOS_DIR; folder.mkdir(parents=True, exist_ok=True)
    stem=f'{a.policy}_{a.scenario}_{a.seed}'
    env=make_env(a.scenario,'rgb_array' if a.record else 'human')
    writer=imageio.get_writer(folder/f'{stem}.mp4',fps=25,codec='libx264',macro_block_size=1) if a.record else None
    names=['OFF','LEFT','MAIN','RIGHT']
    try: font=ImageFont.truetype('arial.ttf',17)
    except OSError: font=ImageFont.load_default()
    last_frame=None
    def display(env,row):
        nonlocal last_frame
        terminal=(not env.unwrapped.lander.awake or env.unwrapped.game_over or abs(row['x'])>=1 or row['step']==1000)
        if writer and (row['step']%2==0 or terminal):
            frame=Image.fromarray(env.render())
            canvas=Image.new('RGB',(600,480),'white'); canvas.paste(frame,(0,0))
            draw=ImageDraw.Draw(canvas)
            draw.text((12,406),f"{a.policy}  seed={a.seed}  {a.scenario}",font=font,fill='black')
            draw.text((12,430),f"t={row['step']/50:.2f}s  action={names[row['action']]}  return={row['cumulative_return']:.1f}",font=font,fill='black')
            draw.text((12,454),f"x={row['x']:.2f}  vy={row['vy']:.2f}  angle={row['angle']:.2f}",font=font,fill='black')
            writer.append_data(np.asarray(canvas))
            last_frame=canvas
            if row['step'] in (20,100,200,300,400,500,600,800,1000):
                canvas.save(folder/f'{stem}_step{row["step"]}.png')
        # Gymnasium's human renderer already regulates the 50 Hz display clock.
    try:
        result,trace=episode(policy,a.seed,a.scenario,trace=True,env=env,on_step=display)
        if writer and last_frame is not None:
            last_frame.save(folder/f'{stem}_final.png')
            for _ in range(25): writer.append_data(np.asarray(last_frame))
    finally:
        if writer: writer.close()
        env.close()
    save_csv(folder/f'{stem}_trace.csv',trace)
    (folder/f'{stem}_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
