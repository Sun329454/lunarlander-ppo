"""Paired physics check using frozen policies; does not claim retraining gains."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import pandas as pd
import torch
from stable_baselines3 import PPO

from lunarlander.common import make_env,save_csv
from lunarlander.contact_env import contact_parameters
from lunarlander.friction_diagnostics import contact_episode
from lunarlander.paths import ROOT
from lunarlander.provenance import record_provenance
from lunarlander.study_reward import sha,write_json


def run(task):
    model_path,training_seed,version,seeds,scenarios=task
    torch.set_num_threads(1); model=PPO.load(model_path,device='cpu'); rows=[]
    for scenario in scenarios:
        env=make_env(scenario,environment_version=version)
        try:
            for seed in seeds:
                rows.append(dict(training_seed=training_seed,**contact_episode(model,seed,scenario,env)))
        finally:env.close()
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'artifacts'/'friction_v1')
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args(); root=args.output.resolve()
    if root.exists():raise FileExistsError(root)
    if args.workers<1:p.error('workers must be positive')
    scenarios=['nominal','wind','combined_20_2']; versions=['contact-v1','friction-v1']; seeds=list(range(82000,82020))
    models={s:ROOT/'artifacts'/'wind_focus_v1'/'runs'/f'focused_seed{s}'/'best_model.zip' for s in (42,43,44)}
    protocol=dict(purpose='physics diagnostic with unchanged existing policies; not a trained-policy performance study',
        scenarios=scenarios,environment_versions=versions,seeds=seeds,
        contact_parameters={v:contact_parameters(v) for v in versions},
        models={s:dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path)) for s,path in models.items()},
        demos=dict(training_seed=42,episode_seed=81000,scenarios=scenarios),
        metrics=dict(contact_slip_estimate_m='sum over frames of maximum absolute foot/ground contact tangential velocity divided by FPS; post-solver sampling estimate',
            post_contact_center_path_m='body horizontal path after first ground contact; includes pivoting and flight, not a foot slip measure',
            first_contact_points_in_pad='all actual manifold points at first leg/ground contact within pad horizontal bounds'))
    root.mkdir(parents=True); write_json(root/'protocol.json',protocol)
    record_provenance(root,sources=sorted((ROOT/'lunarlander').glob('*.py'))+[Path(__file__)])
    tasks=[(str(path),seed,version,seeds,scenarios) for seed,path in models.items() for version in versions]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(run,tasks):
            rows.extend(batch); print(f'Checked {len(rows)}/360 episodes',flush=True)
    data=pd.DataFrame(rows)
    expected={(s,v,c,seed) for s in models for v in versions for c in scenarios for seed in seeds}
    assert set(data[['training_seed','environment_version','scenario','seed']].itertuples(index=False,name=None))==expected
    assert len(data)==len(expected)
    for seed,path in models.items():assert sha(path)==protocol['models'][seed]['sha256']
    metrics=['physical_pad_success','crashed','timeout','contact_slip_estimate_m','peak_contact_slip_speed_m_s',
        'post_contact_center_path_m','liftoff_events','airborne_steps_after_contact','max_abs_angle_after_contact',
        'first_contact_outside_then_pad','center_outside_then_pad']
    summary=data.groupby(['scenario','environment_version'])[metrics].mean().reset_index()
    save_csv(root/'episodes.csv',rows); save_csv(root/'summary.csv',summary.to_dict('records'))
    lines=['# 高摩擦环境检查','',
        '只改变地面与起落架的有限摩擦系数，均设为 2.0；不锁定位置，不添加焊接关节，不改变地形、发动机、碰撞失败或触地停风规则。',
        '旧地表摩擦为 0.1，旧起落架使用 Box2D 默认值 0.2；地形底部兜底边界原为 0.2。',
        '使用原来 3 个 focused-v1 模型，在相同地形与风种子上配对检查，共 360 回合；模型没有针对新摩擦重新训练。','',
        '| 场景 | 环境 | 接触滑移估计均值（m） | 目标区停稳率 | 碰撞率 | 再次离地次数均值 |',
        '|---|---|---:|---:|---:|---:|']
    for r in summary.itertuples():
        lines.append(f'| {r.scenario} | {r.environment_version} | {r.contact_slip_estimate_m:.4f} | {r.physical_pad_success:.1%} | {r.crashed:.1%} | {r.liftoff_events:.2f} |')
    lines+=['','滑移估计对每一物理步的实际接触点取最大切向相对速度，再乘时间步长累积；它是离散采样估计，不是精确接触路径积分。',
        '机身横移与脚底滑移分别记录：脚不滑时，机身仍可绕关节旋转或倾倒，也可能离地后再次落下。',
        '高摩擦不等于无限静摩擦或脚部焊死。触地过快仍可能滑动；较强抓地力也可能增加翻倒风险。',
        '这些结果用于确认环境改动，不代表新环境训练后的性能，也不能与旧环境 67% 的结果直接比较。',
        '成功判据仍为最后目标区停稳；高摩擦本身不把这一指标变为首次触地精准率。',
        'demos 使用事先固定的训练种子 42 和场景种子 81000，左右为同一模型在旧/新环境中的完整过程。']
    (root/'report.md').write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
    write_json(root/'completed.json',dict(episodes=len(rows),paired_physics_check=True,policies_retrained=False))
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
