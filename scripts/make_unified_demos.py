"""Replay fixed cases and deterministic post-test recovery/regression examples."""
import argparse
import json
from pathlib import Path
import pandas as pd
from lunarlander.current import main as run
from lunarlander.paths import ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    d=pd.read_csv(ROOT/'artifacts/control_benchmark_v3/test.csv')
    keys=['model','wind','turb','seed']
    off=d[d.arm=='ema_force'].set_index(keys).sort_index()
    on=d[d.arm=='force_settle'].set_index(keys).sort_index()
    recovery=on[(on.success==1)&(off.success==0)].index[0]
    regression=on[(on.success==0)&(off.success==1)].index[0]
    jobs=[('nominal',201,0,0,840000,False),('strong',201,20,2,840000,False)]
    for name,key in [('recovery',recovery),('regression',regression)]:
        for disabled in (True,False):
            jobs.append((name+('_disabled' if disabled else '_enabled'),*map(int,key),disabled))
    selection=dict(fixed='Model 201, first unified environment seed 840000, nominal and 20/2, selected independently of outcome.',
        posthoc='First recovery and first regression in lexicographic model/wind/turb/seed order; explicitly post-test examples, not aggregate evidence.',
        jobs=[dict(name=n,model=m,wind=w,turb=t,seed=s,no_settle=b) for n,m,w,t,s,b in jobs])
    (a.output/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    lines=['# 当前控制器回放','',
        '统一测试种子下的回放；视频按原速度展示。固定案例为模型 201、环境种子 840000 的无风和强组合风。改善与退步案例为测试后按模型/风况/环境种子顺序取出的第一例，不能代替总体统计。', '',
        '每段视频均与无画面回放、冻结的统一测试记录核对一致。关闭停火组仍保留仅横向力补偿。', '',
        '| 视频 | 模型 | 环境种子 | 风/转矩 | 成功 | 超时 |', '|---|---:|---:|---|---:|---:|']
    labels={'nominal':'固定无风','strong':'固定强组合风','recovery_disabled':'救回案例：停火关闭','recovery_enabled':'救回案例：停火启用','regression_disabled':'退步案例：停火关闭','regression_enabled':'退步案例：停火启用'}
    for name,model,w,t,seed,disabled in jobs:
        folder=a.output/name
        args=['--output',str(folder),'--model',str(model),'--seed',str(seed),'--wind',str(w),'--turbulence',str(t),'--video']
        if disabled:args.append('--no-settle')
        run(args)
        r=json.loads((folder/'result.json').read_text(encoding='utf-8'))
        assert r['rendered_matches_headless'] and r['matches_locked_test']
        result=r['result']
        lines.append(f"| [{labels[name]}]({name}/replay.mp4) | {model} | {seed} | {w}/{t} | {result['success']} | {result['timeout']} |")
    lines += ['', '[全部 82,500 回合统计](../control_benchmark_v3/report.md) · [原始选例记录](selection.json)', '',
        '总体上停火救回 69 个原超时回合、新增 1 个失败；当前组合强组合风成功率仍只有 46.40%。']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':main()
