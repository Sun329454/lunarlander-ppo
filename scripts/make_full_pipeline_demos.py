"""Fixed-seed complete-pipeline videos, including unsuccessful outcomes."""
import argparse
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch

from lunarlander.compare import compose
from lunarlander.demo import frame_with_telemetry
from lunarlander.landing import landing_state
from lunarlander.landing_finish import FinishConfig
from lunarlander.paths import ROOT
from lunarlander.study_full_pipeline import runtime,replay,read,write,verify_sources,audit_training,sha
from lunarlander.study_full_recheck import replay as replay_finish,verify as verify_recheck
from lunarlander.study_probe import WINDOW_MASK


def record(out,study,model,seed,grid,arm,config,finish=None):
    env,policy,cal=runtime(study,'full',model,grid,render_mode='rgb_array')
    original_step=env.step
    executed=[0]
    def traced_step(action):
        before=env.obs()
        executed[0]=(env.prefix(before[:10]) if env.phase==0 else
                     env.window(before*WINDOW_MASK) if env.phase==1 else action)
        return original_step(action)
    env.step=traced_step
    writer=imageio.get_writer(str(out/f'{arm}.mp4'),fps=25,codec='libx264',macro_block_size=1)
    labels={'none':'完整训练：无补偿','force_only':'完整训练：仅横向力补偿','baseline':'完整训练：仅横向力补偿',
            'predict':'复核候选：触地前预判','settle':'复核候选：接地后停止点火','combined':'复核候选：预判与停止点火'}
    rows=[];frames=[];total=0.
    def on_step(env,obs,step,action,reward,term,trunc):
        nonlocal total
        total+=reward
        row=dict(step=step,action=int(executed[0]),x=float(obs[0]),y=float(obs[1]),vx=float(obs[2]),vy=float(obs[3]),
                 angle=float(obs[4]),angular_velocity=float(obs[5]),left_contact=int(obs[6]),right_contact=int(obs[7]),
                 cumulative_return=total)
        rows.append(row)
        if step%2==0 or term or trunc:
            state=landing_state(env.unwrapped,obs,term,trunc)
            outcome=('SUCCESS' if state['physical_pad_success'] else 'TIMEOUT' if trunc and not term else 'FAILURE') if term or trunc else None
            canvas=frame_with_telemetry(env,row,labels[arm],f'W={grid[0]},T={grid[1]}',seed,outcome=outcome)
            writer.append_data(np.asarray(canvas))
            if term or trunc:
                canvas.save(out/f'{arm}_final.png')
                for _ in range(25):writer.append_data(np.asarray(canvas))
    try:
        result=(replay(env,policy,cal,config,arm,seed,on_step=on_step) if finish is None else
                replay_finish(env,policy,cal,config,FinishConfig(**finish),seed,on_step=on_step))
    finally:writer.close();env.close()
    env,policy,cal=runtime(study,'full',model,grid)
    try:
        check=(replay(env,policy,cal,config,arm,seed) if finish is None else
               replay_finish(env,policy,cal,config,FinishConfig(**finish),seed))
    finally:env.close()
    if result!=check:raise ValueError('Rendering changed the outcome or trajectory statistics')
    pd.DataFrame(rows).to_csv(out/f'{arm}_trace.csv',index=False)
    write(out/f'{arm}_result.json',dict(result=result,rendered_matches_headless=True))
    return result


def check_test(result,source,model,arm,seed,grid):
    d=source[(source.model==model)&(source.arm==arm)&(source.seed==seed)&(source.wind==grid[0])&(source.turb==grid[1])]
    if len(d)!=1:raise ValueError('Missing unique locked test episode')
    for k in ('success','timeout','steps','fuel'):
        if not np.isclose(result[k],d.iloc[0][k],atol=1e-9,rtol=0):raise ValueError(f'Video differs from test: {k}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--recheck',type=Path)
    a=p.parse_args();torch.set_num_threads(1);study=a.study.resolve();protocol=verify_sources(study)
    audit_training(study,calibrated=True)
    out=study/'demos';out.mkdir(exist_ok=False);plan=protocol['demo'];source=pd.read_csv(study/'episodes.csv')
    source=source[source.cohort=='full'];cards=[];meta=[]
    for grid in plan['grids']:
        if grid not in protocol['final_test']['grid']:continue
        folder=out/f'wind_{grid[0]}_{grid[1]}';folder.mkdir();results={}
        for arm in ('none','force_only'):
            r=record(folder,study,plan['model'],plan['seed'],grid,arm,protocol['compensation'])
            check_test(r,source,plan['model'],arm,plan['seed'],grid);results[arm]=r
        compose(folder/'none.mp4',folder/'force_only.mp4',folder/'comparison.mp4','完整训练模型：同一初始条件下的补偿对照')
        meta.append(dict(grid=grid,results=results))
        cards.append(f'<h2>W={grid[0]}, T={grid[1]}</h2><video controls preload="metadata" style="width:100%" src="{folder.name}/comparison.mp4"></video>')
    if a.recheck:
        rp,rs=verify_recheck(a.recheck);summary=read(a.recheck/'summary.json');rplan=rp['demo']
        candidate=summary['recommendation'] if summary['recommendation']!='baseline' else 'settle'
        rsource=pd.read_csv(a.recheck/'test.csv');folder=out/'candidate_recheck';folder.mkdir();results={}
        for arm in ('baseline',candidate):
            r=record(folder,study,rplan['model'],rplan['seed'],rplan['grid'],arm,rp['compensation'],finish=rp['candidates'][arm])
            check_test(r,rsource,rplan['model'],arm,rplan['seed'],rplan['grid']);results[arm]=r
        compose(folder/'baseline.mp4',folder/f'{candidate}.mp4',folder/'comparison.mp4','完整训练后的候选复核：固定种子展示')
        meta.append(dict(recheck=rp['demo'],candidate=candidate,adopted=summary['recommendation'],results=results))
        cards.append(f'<h2>候选复核：{candidate}</h2><p>本轮门槛判定为 {summary["recommendation"]}；候选视频不代表已采用。</p>'
                     '<video controls preload="metadata" style="width:100%" src="candidate_recheck/comparison.mp4"></video>')
    write(out/'verification.json',dict(plan=plan,videos=meta,source_sha=sha(Path(__file__)),all_match_locked_test_and_headless=True))
    (out/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>完整训练链对照</title>'
        '<body style="font-family:Arial,SimHei,sans-serif;color:black;max-width:1200px;margin:24px auto">'
        '<h1>完整训练链对照</h1><p>模型及环境种子在训练前固定，不按成败选片。50 Hz 物理仿真每两步采帧，25 fps 原速播放；先结束的一侧保持最后一帧。</p>'
        +''.join(cards)+'<p><a href="../report.md">完整样本结果</a></p></body></html>',encoding='utf-8')
    print(f'{len(meta)} paired videos verified against headless and locked test records.')


if __name__=='__main__':main()
