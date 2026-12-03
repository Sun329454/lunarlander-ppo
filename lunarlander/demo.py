"""Model replay with telemetry; recording and live view share the same frames."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from .common import SCENARIOS, episode, make_env, save_csv
from .paths import RUNS_DIR, DEMOS_DIR
from .contact_env import ENVIRONMENT_VERSIONS,DEFAULT_ENVIRONMENT


def font(size, chinese=False):
    names=['C:/Windows/Fonts/simhei.ttf','simhei.ttf'] if chinese else ['C:/Windows/Fonts/arial.ttf','arial.ttf']
    for name in names:
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default(size=size)


def frame_with_telemetry(env,row,label,scenario,seed,outcome=None,interactive=False,guidance=False):
    frame=Image.fromarray(env.render())
    canvas=Image.new('RGB',(600,620 if guidance else 572),'white')
    canvas.paste(frame,(0,40))
    draw=ImageDraw.Draw(canvas)
    version=getattr(env.unwrapped,'environment_version','legacy-v3')
    draw.text((12,7),f'{label} [{version}]',font=font(22,True),fill='black')
    body=font(17)
    action=['OFF','LEFT ENGINE','MAIN ENGINE','RIGHT ENGINE'][row['action']]
    lines=[
        f"scenario={scenario}   seed={seed}   t={row['step']/50:.2f}s",
        f"action={action}   return={row['cumulative_return']:.1f}",
        f"x={row['x']:.3f}   vy={row['vy']:.3f}   angle={row['angle']:.3f}",
        f"feet=({int(row['left_contact'])},{int(row['right_contact'])})",
        f"outcome={outcome}" if outcome else ('Space: pause | R: replay | Esc: exit' if interactive else 'status=RUNNING'),
    ]
    if guidance:
        from .descent import descent_reference
        obs=[row[k] for k in ('x','y','vx','vy','angle','angular_velocity','left_contact','right_contact')]
        reference=descent_reference(obs)
        lines += [f"reference={reference['guidance_phase'].upper()}   vx={row['vx']:.3f}",
                  f"y target={reference['target_height']:.3f}   vy target={reference['target_vy']:.3f}"]
    for i,line in enumerate(lines): draw.text((12,444+i*24),line,font=body,fill='black')
    return canvas


def replay(policy,seed,scenario,folder,stem,label,record=True,speed=1.0,environment_version=DEFAULT_ENVIRONMENT,guidance=False):
    """Record an unmodified episode. Never overwrite an existing replay."""
    folder=Path(folder)
    if record:
        folder.mkdir(parents=True,exist_ok=True)
        for suffix in ('_result.json','_trace.csv','.mp4'):
            if (folder/f'{stem}{suffix}').exists():
                raise FileExistsError(f'Replay exists: {folder/stem}; choose another output/name')
    env=make_env(scenario,'rgb_array',environment_version=environment_version)
    writer=imageio.get_writer(folder/f'{stem}.mp4',fps=25,codec='libx264',macro_block_size=1) if record else None
    last_row=None
    screen=None
    if not record:
        import pygame
        pygame.init()
        screen=pygame.display.set_mode((600,572))
        pygame.display.set_caption('LunarLander | Space pause | R replay | Esc exit')
        clock=pygame.time.Clock()
    def display(env,row):
        nonlocal last_row
        last_row=row
        terminal=(not env.unwrapped.lander.awake or env.unwrapped.game_over or abs(row['x'])>=1 or row['step']==1000)
        if record:
            if row['step']%2==0 or terminal:
                writer.append_data(np.asarray(frame_with_telemetry(env,row,label,scenario,seed,guidance=guidance)))
        else:
            import pygame
            paused=False
            while True:
                for event in pygame.event.get():
                    if event.type==pygame.QUIT or (event.type==pygame.KEYDOWN and event.key==pygame.K_ESCAPE):
                        raise KeyboardInterrupt
                    if event.type==pygame.KEYDOWN:
                        if event.key==pygame.K_r: raise ReplayRequested()
                        if event.key==pygame.K_SPACE: paused=not paused
                canvas=frame_with_telemetry(env,row,label,scenario,seed,interactive=True,guidance=guidance)
                screen.blit(pygame.image.fromstring(canvas.tobytes(),canvas.size,'RGB'),(0,0))
                pygame.display.flip()
                clock.tick(30 if paused else max(1,round(50*speed)))
                if not paused: break
    try:
        result,trace=episode(policy,seed,scenario,trace=True,env=env,on_step=display)
        canvas=frame_with_telemetry(env,last_row,label,scenario,seed,result['outcome'],guidance=guidance)
        if writer:
            canvas.save(folder/f'{stem}_final.png')
            for _ in range(25): writer.append_data(np.asarray(canvas))
        elif screen:
            import pygame
            screen.blit(pygame.image.fromstring(canvas.tobytes(),canvas.size,'RGB'),(0,0))
            pygame.display.flip()
            # Result stays visible until replay/exit; simulation is already finished.
            waiting=True
            while waiting:
                for event in pygame.event.get():
                    if event.type==pygame.QUIT or (event.type==pygame.KEYDOWN and event.key==pygame.K_ESCAPE):
                        waiting=False
                    if event.type==pygame.KEYDOWN and event.key==pygame.K_r: raise ReplayRequested()
                clock.tick(30)
    finally:
        if writer: writer.close()
        env.close()
        if not record:
            import pygame
            pygame.quit()
    if record:
        save_csv(folder/f'{stem}_trace.csv',trace)
        (folder/f'{stem}_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


class ReplayRequested(Exception):
    pass


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--policy',default='ppo_seed42')
    p.add_argument('--model',type=Path,help='Explicit PPO checkpoint, overrides --policy')
    p.add_argument('--label',help='Display label')
    p.add_argument('--seed',type=int,default=30000)
    p.add_argument('--scenario',choices=list(SCENARIOS),default='nominal')
    p.add_argument('--record',action='store_true')
    p.add_argument('--output',type=Path,default=DEMOS_DIR)
    p.add_argument('--name',help='Output filename stem')
    p.add_argument('--speed',type=float,default=1,help='Live playback speed; 0.5 = half speed')
    p.add_argument('--environment-version',choices=ENVIRONMENT_VERSIONS,default=DEFAULT_ENVIRONMENT)
    a=p.parse_args()
    if a.speed<=0: p.error('speed must be positive')
    torch.set_num_threads(1)
    policy=PPO.load(a.model,device='cpu') if a.model else (a.policy if a.policy in ('random','heuristic')
        else PPO.load(RUNS_DIR/a.policy/'best_model.zip',device='cpu'))
    stem=a.name or f'{a.policy}_{a.scenario}_{a.seed}'
    while True:
        try:
            result=replay(policy,a.seed,a.scenario,a.output,stem,a.label or a.policy,a.record,a.speed,a.environment_version)
            print(json.dumps(result),flush=True)
            break
        except ReplayRequested:
            continue
        except KeyboardInterrupt:
            break


if __name__=='__main__': main()
