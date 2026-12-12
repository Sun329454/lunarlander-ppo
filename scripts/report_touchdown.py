"""Descriptive, contact-conditioned diagnostics; no causal or tuning claims."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def rotation_summary(pre_theta,post_theta):
    angles=np.asarray(post_theta,dtype=float)
    opposite=np.maximum(0,-np.sign(pre_theta)*np.degrees(angles))
    return dict(opposite_peak_deg=float(opposite.max()),
        crossed_opposite_5deg=int(abs(np.degrees(pre_theta))>5 and opposite.max()>5),
        total_rotation_path_deg=float(np.degrees(np.abs(np.diff(np.r_[pre_theta,angles])).sum())))


def enrich(out,data):
    rows=[]
    for (cohort,model,arm),group in data.groupby(['cohort','model','arm']):
        traces=pd.read_csv(out/'traces'/f'{cohort}_{model}_{arm}.csv.gz')
        episodes={seed:t for seed,t in traces.groupby('seed')}
        for _,r in group.iterrows():
            if pd.isna(r.first_step):continue
            episode=episodes[r.seed]
            post=episode.query('step >= @r.first_step')
            pre_theta=float(episode[episode.step==r.first_step-1].iloc[0].theta)
            early=post[post.step<=r.first_step+10];tail=post.tail(50)
            peak=early.loc[early.omega.abs().idxmax()]
            rows.append(dict(cohort=cohort,model=model,arm=arm,seed=int(r.seed),
                peak_righting=int(peak.theta*peak.omega<0),
                final_angle_reduced=int(r.final_theta_deg<r.pre_theta_deg),
                early_angle_reduction=r.pre_theta_deg-float(np.degrees(abs(early.iloc[-1].theta))),
                tail_samples=len(tail),tail_vx=tail.vx.abs().median(),tail_omega=tail.omega.abs().median(),
                tail_both_fraction=tail.legs.eq(2).mean(),tail_inside_fraction=tail.center_in_pad.mean(),
                tail_off=tail.action.eq(0).mean(),tail_side=tail.action.isin([1,3]).mean(),tail_main=tail.action.eq(2).mean(),
                post_slip_estimate=post.loc[post.legs>0,'slip_speed'].sum()/50,
                post_center_path=post.x_world.diff().abs().sum(),
                **rotation_summary(pre_theta,post.theta)))
    return data.merge(pd.DataFrame(rows),on=['cohort','model','arm','seed'],how='left',validate='one_to_one')


def risk_table(data):
    d=data[(data.arm=='candidate')&(data.first_pad==1)].copy()
    d['fast']=d.pre_vx>.3;d['tilted']=d.pre_theta_deg>20
    t=d.groupby(['cohort','fast','tilted']).success.agg(n='size',successes='sum').reset_index()
    t['failures']=t.n-t.successes;t['failure_rate']=t.failures/t.n
    return t


def plot_risk(table,out):
    plt.rcParams.update({'font.family':['Arial','SimHei'],'axes.unicode_minus':False,
        'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
        'axes.edgecolor':'black','font.size':11})
    fig,ax=plt.subplots(figsize=(10,5.5));xs=np.arange(4)
    for offset,cohort,label,color in [(-.19,'historical','原有三个模型','#2764a5'),(.19,'fresh','五个新模型','#d28c36')]:
        d=table[table.cohort==cohort].sort_values(['fast','tilted'])
        bars=ax.bar(xs+offset,100*d.failure_rate,.36,label=label,color=color)
        for bar,(_,r) in zip(bars,d.iterrows()):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.5,f'{int(r.failures)}/{int(r.n)}',ha='center',fontsize=10,color='black')
    ax.set_xticks(xs,['横速较低、倾角较小','横速较低、倾角较大','横速较高、倾角较小','横速较高、倾角较大'])
    ax.set_ylabel('首次脚触点入台后失败比例（%）');ax.set_ylim(0,75)
    ax.set_title('触地横速与倾角的联合分组',fontsize=17,pad=18)
    ax.legend(frameon=False,loc='upper left');ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(bottom=.24,top=.85,left=.10,right=.98)
    fig.text(.10,.08,'资料来源：LunarLander 模拟实验',color='black')
    fig.text(.10,.035,'注：强组合风；横速阈值为归一化 0.3，倾角阈值为 20°。柱上为失败数/样本数；仅作描述分组。',fontsize=10,color='black')
    fig.savefig(out/'joint_risk.png',dpi=170);fig.savefig(out/'joint_risk.pdf');plt.close(fig)


def select_cases(data):
    d=data[(data.cohort=='fresh')&(data.arm=='candidate')&(data.first_pad==1)]
    cases=[]
    for category in ('body_collision','stable_outside','timeout'):
        g=d[d.outcome==category].copy()
        if category=='body_collision':g=g[g.first_center_in_pad==1]
        elif category=='stable_outside':g=g[g.first_center_in_pad==0]
        else:g=g[(g.final_center_in_pad==1)&(g.final_legs==2)]
        cols=['pre_vx','pre_theta_deg','pre_vy','first_margin']
        scale=(g[cols].quantile(.75)-g[cols].quantile(.25)).replace(0,1)
        g['distance']=(((g[cols]-g[cols].median())/scale)**2).sum(axis=1)
        r=g.sort_values(['distance','model','seed']).iloc[0]
        cases.append(dict(category=category,cohort='fresh',model=int(r.model),arm='candidate',seed=int(r.seed),
            selection='Post-hoc diagnostic example nearest within-category median precontact state (IQR scaled); not representative efficacy evidence.',
            constraints='First foot contact inside; body collision starts with center inside, stable-outside starts with center outside, timeout ends with two feet and center inside.',
            first_step=int(r.first_step),steps=int(r.steps),success=int(r.success),timeout=int(r.timeout),fuel=float(r.fuel)))
    return cases


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args();out=a.study
    data=enrich(out,pd.read_csv(out/'episodes.csv'));data.to_csv(out/'enriched.csv',index=False)
    risk=risk_table(data);risk.to_csv(out/'joint_risk.csv',index=False);plot_risk(risk,out)
    inside=data[(data.arm=='candidate')&(data.first_pad==1)]
    lines=['# 触地横速、倾角与接触后旋转诊断','',
        '固定 axis-adaptive-v1 的原有双通道补偿与新横向力补偿，回放强组合风 W=20、T=2 的全部 1,600 回合；8 个模型各 100 个种子、两个控制组。结果、首触时刻、首触位置、燃料和回合长度均与原测试一致。下面主结论针对当前推荐的仅横向力补偿，原模型与新模型分别报告。','',
        '这是对已有测试集的事后诊断，没有用这些数据重新选择控制参数、训练模型或改变奖励。首次入台指真实脚触点在平台内，不要求机身中心也在平台内。触地前数据取第一只脚接触前一帧（20 ms），避免把碰撞后已变化的速度当作撞击速度。','']
    metrics=[('pre_vx','触地前横速绝对值（归一化）'),('pre_theta_deg','触地前倾角绝对值（°）'),
        ('pre_omega','触地前角速度绝对值（rad/s）'),('first_omega','首触帧角速度绝对值（rad/s）'),
        ('peak_omega_02','首触后 0.2 秒内峰值角速度（rad/s）'),('post_peak_theta_deg','接触后最大倾角（°）')]
    summaries={}
    for cohort,title in [('historical','原有三个模型'),('fresh','五个从头训练模型')]:
        g=inside[inside.cohort==cohort];ok=g[g.success==1];bad=g[g.success==0]
        counts=g.outcome.value_counts().to_dict();summaries[cohort]=dict(n=len(g),counts=counts)
        lines += ['## '+title,'',f'首触脚点入台 {len(g)} 回合，最终成功 {len(ok)}，失败 {len(bad)}。',
            '', '| 指标中位数 | 最终成功 | 最终失败 |','|---|---:|---:|']
        for key,label in metrics:lines.append(f'| {label} | {ok[key].median():.3f} | {bad[key].median():.3f} |')
        collisions=bad[bad.outcome=='body_collision'];outside=bad[bad.outcome=='stable_outside'];timeouts=bad[bad.outcome=='timeout']
        quiet=timeouts[(timeouts.tail_samples==50)&(timeouts.tail_both_fraction==1)&(timeouts.tail_inside_fraction==1)]
        lines += ['',f'失败构成：机身碰撞 {len(collisions)}，平台外停稳 {len(outside)}，超时 {len(timeouts)}。',
            '',
            f'- **碰撞并非都发生在越转越歪时。** {int(collisions.final_angle_reduced.sum())}/{len(collisions)} 次碰撞时倾角小于首触前；首触后至碰撞的时间中位数 {collisions.crash_delay.median():.2f} 秒。碰撞组触前横速、倾角、竖速中位数为 {collisions.pre_vx.median():.3f}、{collisions.pre_theta_deg.median():.1f}°、{collisions.pre_vy.median():.3f}；成功组为 {ok.pre_vx.median():.3f}、{ok.pre_theta_deg.median():.1f}°、{ok.pre_vy.median():.3f}。',
            f'- **绝对倾角下降可能掩盖回正过冲。** 碰撞组 {int(collisions.crossed_opposite_5deg.sum())}/{len(collisions)}、成功组 {int(ok.crossed_opposite_5deg.sum())}/{len(ok)} 出现从原先超过 5° 的倾斜，越过竖直后向另一侧摆过 5°。碰撞组向另一侧摆动的峰值中位数为 {collisions.opposite_peak_deg.median():.1f}°，成功组 {ok.opposite_peak_deg.median():.1f}°；接触后的累计角度路程为 {collisions.total_rotation_path_deg.median():.1f}°、{ok.total_rotation_path_deg.median():.1f}°。5° 仅用于描述，部分成功回合也会越过此值。',
            f'- **单脚先接触本身很常见。** 首触同时双脚接地只有 {int((g.first_legs==2).sum())}/{len(g)} 回合。首触后 0.2 秒内获得双脚接触：成功组 {int(ok.both_by_02.sum())}/{len(ok)}，失败组 {int(bad.both_by_02.sum())}/{len(bad)}；提前终止且尚未双脚接触时计为未获得，不能解释为纯粹的控制延迟。',
            f'- **脚点入台不等于机身中心已入台。** 失败组有 {int((bad.first_center_in_pad==0).sum())}/{len(bad)} 在首触时中心仍在平台外；最终平台外停稳组中 {int((outside.first_center_in_pad==0).sum())}/{len(outside)} 从一开始中心就在平台外。',
            f'- **超时需单独处理。** {len(quiet)}/{len(timeouts)} 个超时回合最后一秒始终双脚接地、中心在平台内；其中 {int((quiet.tail_side>0).sum())} 个仍点过侧发动机。这些回合最后一秒横速和角速度的回合中位数再取中位数为 {quiet.tail_vx.median():.4f}、{quiet.tail_omega.median():.4f} rad/s。它们未自然休眠，因此原成功定义仍判为失败；需要另做关机条件对照，不能直接把它们改判成功。','']
        summaries[cohort].update(collision_angle_reduced=int(collisions.final_angle_reduced.sum()),
            collision_crossed_opposite_5deg=int(collisions.crossed_opposite_5deg.sum()),
            success_crossed_opposite_5deg=int(ok.crossed_opposite_5deg.sum()),
            collision_delay_median=float(collisions.crash_delay.median()),center_outside_at_touch=int((bad.first_center_in_pad==0).sum()),
            timeout_last_second_both_inside=len(quiet),timeout_quiet_side_firing=int((quiet.tail_side>0).sum()))
    lines += ['## 横速和倾角要联合看','',
        '以归一化横速 0.3（约 1.5 Box2D 世界单位/秒）和倾角 20°作描述分组；阈值不是新奖励或安全阈值。','',
        '| 模型组 | 横速 | 倾角 | 失败 / 首触入台回合 | 失败比例 |','|---|---|---|---:|---:|']
    for _,r in risk.iterrows():lines.append(f'| {"原有" if r.cohort=="historical" else "新模型"} | {">0.3" if r.fast else "≤0.3"} | {">20°" if r.tilted else "≤20°"} | {r.failures}/{r.n} | {r.failure_rate:.1%} |')
    lines += ['','![触地横速与倾角的联合分组](joint_risk.png)','',
        '## 当前判断与下一步','',
        '1. 优先验证触地前的联合减速：横向纠偏、下降制动与姿态回正需要同时考虑。当前碰撞组不仅倾斜较大，横速和下降速度也较大；单独把倾角或角速度罚得更重，可能妨碍必要的纠偏与回正。',
        '2. 将脚点、机身中心和平台边缘余量一起记录。有限高摩擦不等于把机身固定在地面；绕脚旋转仍会移动机身中心。先改善接触几何，不靠把平台外停稳改判成功。',
        '3. 对双脚接地、中心在台内且运动很小但持续超时的回合，可独立检验短暂关闭发动机是否有帮助。条件必须包含接触、位置、速度和持续时间，并允许失稳后恢复控制；本轮仅提出待检验方向，没有部署该规则。','',
        '## 解释限制与复现','',
        '- 这些是分组关联，成功/失败组进入接触时的状态、模型、地形和后续动作不同。数据不能证明倾角、横速或点火中的任一项是唯一原因。',
        '- 首触角速度变化是这一物理步所有作用的净结果，不能直接称为接触冲量。大角速度也可能正在回正，不等于更歪。',
        '- 首触后 0.2 秒统计到第 10 步或提前终止为止，不补造终止后的轨迹；`early_samples` 和 `early_full_window` 保留观察时长。',
        '- 横/竖速沿用归一化观测；角速度直接读 Box2D 的 rad/s。旧评估 CSV 的归一化角速度乘 2.5 才是 rad/s，不能混用。',
        '- 三段诊断视频按失败类型事后选取，不能代表平均效果或作为改进前后对照。选择规则与原始种子写入 `cases.json`。','',
        '```bash','python -m lunarlander.touchdown_diagnostic --output artifacts/touchdown_recheck --workers 6',
        'python -m scripts.report_touchdown --study artifacts/touchdown_recheck',
        'python -m scripts.make_touchdown_demos --study artifacts/touchdown_recheck','```','',
        '[全部逐回合指标](enriched.csv) · [原数据一致性检查](replay_check.json) · [诊断视频](demos/index.html)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    (out/'cases.json').write_text(json.dumps(select_cases(data),indent=2),encoding='utf-8')
    inside.groupby(['cohort','success'])[[m[0] for m in metrics]].median().to_csv(out/'medians.csv')
    data.groupby(['cohort','arm','first_pad','outcome']).size().rename('n').to_csv(out/'outcomes.csv')
    print(json.dumps(summaries,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
