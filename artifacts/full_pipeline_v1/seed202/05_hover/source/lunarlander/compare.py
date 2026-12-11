"""Side-by-side videos from identical episode seeds, with explicit selection notes."""
import argparse
import hashlib
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from .common import SCENARIOS
from .demo import replay, font
from .contact_env import ENVIRONMENT_VERSIONS,DEFAULT_ENVIRONMENT


def compose(left,right,output,title):
    readers=[imageio.get_reader(str(left)),imageio.get_reader(str(right))]
    final=[None,None]; done=[False,False]
    writer=imageio.get_writer(str(output),fps=25,codec='libx264',macro_block_size=1)
    frames=0
    try:
        while True:
            advanced=False
            for i,reader in enumerate(readers):
                if done[i]: continue
                try:
                    final[i]=reader.get_next_data(); advanced=True
                except (IndexError,StopIteration):
                    done[i]=True
            if not advanced: break
            height=max(frame.shape[0] for frame in final if frame is not None)
            canvas=Image.new('RGB',(1200,height+64),'white')
            draw=ImageDraw.Draw(canvas)
            draw.text((16,10),title,font=font(26,True),fill='black')
            for i,frame in enumerate(final):
                if frame is not None: canvas.paste(Image.fromarray(frame),(i*600,64))
            draw.line((600,64,600,height+64),fill='black',width=1)
            writer.append_data(np.asarray(canvas)); frames+=1
    finally:
        writer.close()
        for reader in readers: reader.close()
    return frames


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--left',type=Path,required=True)
    parser.add_argument('--right',type=Path,required=True)
    parser.add_argument('--left-label',default='标准环境继续训练')
    parser.add_argument('--right-label',default='随机风继续训练')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--scenario',choices=list(SCENARIOS),default='wind')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--title',default='相同初始条件下的策略对比')
    parser.add_argument('--selection-note',default='Fixed demonstration seed; illustrative, not aggregate evidence.')
    parser.add_argument('--environment-version',choices=ENVIRONMENT_VERSIONS,default=DEFAULT_ENVIRONMENT)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    # Resolve both models before making output artifacts.
    torch.set_num_threads(1)
    models=[PPO.load(path,device='cpu') for path in (args.left,args.right)]
    args.output.mkdir(parents=True)
    results=[]
    for model,side,label in zip(models,['control','dr'],[args.left_label,args.right_label]):
        results.append(replay(model,args.seed,args.scenario,args.output,side,label,record=True,environment_version=args.environment_version))
    frames=compose(args.output/'control.mp4',args.output/'dr.mp4',args.output/'comparison.mp4',args.title)
    metadata=dict(seed=args.seed,scenario=args.scenario,environment_version=args.environment_version,selection_note=args.selection_note,
        model_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.left,args.right)],
        results=results,frames=frames,fps=25,
        playback='Both trajectories start at t=0; a completed side holds its last frame. No time warping.')
    (args.output/'comparison.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(metadata,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
