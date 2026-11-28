"""Generate the Chinese report from measured results, with an editable HTML source."""
from pathlib import Path
import json
import html
import math
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from common import ROOT
from analyze import LABELS

def main():
    pdfmetrics.registerFont(TTFont('Hei','C:/Windows/Fonts/simhei.ttf'))
    pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'))
    styles={
        'title':ParagraphStyle('title',fontName='Hei',fontSize=23,leading=32,spaceAfter=18),
        'h1':ParagraphStyle('h1',fontName='Hei',fontSize=16,leading=23,spaceBefore=14,spaceAfter=10,keepWithNext=True),
        'h2':ParagraphStyle('h2',fontName='Hei',fontSize=12,leading=19,spaceBefore=9,spaceAfter=7,keepWithNext=True),
        'body':ParagraphStyle('body',fontName='Hei',fontSize=10.5,leading=17,spaceAfter=8,wordWrap='CJK'),
        'small':ParagraphStyle('small',fontName='Hei',fontSize=8.5,leading=13,spaceAfter=6,wordWrap='CJK'),
        'cell':ParagraphStyle('cell',fontName='Hei',fontSize=9,leading=13,wordWrap='CJK'),
    }
    story=[]; web=[]
    def p(text,style='body'):
        story.append(Paragraph(html.escape(text).replace('\n','<br/>'),styles[style]))
        tag={'title':'h1','h1':'h2','h2':'h3'}.get(style,'p')
        web.append(f'<{tag}>{html.escape(text).replace(chr(10),"<br>")}</{tag}>')
    def table(rows,widths=None):
        cells=[[Paragraph(html.escape(str(x)),styles['cell']) for x in row] for row in rows]
        t=Table(cells,colWidths=widths or [483/len(rows[0])]*len(rows[0]),repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eeeeee')),('LINEBELOW',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,-1),(-1,-1),.7,colors.black),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([t,Spacer(1,10)])
        web.append('<table>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</table>')
    def fig(name,width=483):
        from PIL import Image as PI
        path=ROOT/'figures'/name
        with PI.open(path) as im: h=width*im.height/im.width
        story.append(Image(str(path),width=width,height=h)); story.append(Spacer(1,8))
        web.append(f'<img src="figures/{name}">')
    def page(): story.append(PageBreak()); web.append('<hr>')
    summary=json.loads((ROOT/'results'/'summary.json').read_text(encoding='utf-8'))
    s={(x['policy'],x['scenario']):x for x in summary}
    analysis=json.loads((ROOT/'results'/'analysis.json').read_text(encoding='utf-8'))
    agg=analysis['three_seed_aggregate']; paired=analysis['paired_ppo42_minus_heuristic']
    histories={n:pd.read_csv(ROOT/'runs'/n/'validation.csv') for n in LABELS if n.startswith('ppo')}
    best={n:json.loads((ROOT/'runs'/n/'best_checkpoint.json').read_text()) for n in histories}
    complete={n:json.loads((ROOT/'runs'/n/'completed.json').read_text()) for n in histories}
    cfg=json.loads((ROOT/'runs'/'ppo_seed42'/'config.json').read_text())
    standard=['ppo_seed42','ppo_seed43','ppo_seed44']
    a=s[('ppo_seed42','nominal')]; h=s[('heuristic','nominal')]; no=s[('ppo_noentropy_seed42','nominal')]
    def pct(x): return f'{100*x:.1f}%'
    p('LunarLander 自动着陆系统','title')
    p('强化学习与智能决策（2026 秋）课程项目 7\n成员：孙家桢、金珂琪\n实验材料整理日期：2026 年 11 月 28 日')
    p('摘要','h1')
    p('本项目在 Gymnasium LunarLander-v3 离散动作环境中，使用 Stable-Baselines3 的 PPO 训练自动着陆策略。研究重点是位置、速度、姿态和发动机动作之间的协调，以及评价口径和训练随机性对结论的影响。项目采用原始环境奖励，设置随机动作与官方 heuristic 规则策略作为基准，并开展三个训练种子的复现、单种子熵奖励对照及风和观测噪声测试。')
    p(f"三个标准 PPO 模型在独立标准测试集上的平均回报均值为 {agg['nominal']['mean_of_seed_means']:.1f}，三个种子均值的样本标准差为 {agg['nominal']['sd_of_seed_means']:.1f}；平均稳定着陆率为 {pct(agg['nominal']['mean_success_rate'])}，平均目标区着陆率为 {pct(agg['nominal']['mean_pad_success'])}。规则策略的平均回报为 {h['mean_return']:.1f}，稳定着陆率为 {pct(h['success_rate'])}。这些数值均来自随包逐回合记录，未使用公开预训练模型或虚构实验结果。")
    p('报告将“稳定着陆”“目标区着陆”和“回报达到 200 分”分别统计。训练验证集用于模型选择，最终测试集只用于报告效果。单个模型的回合区间和跨训练种子的差异分别报告，避免将大量测试回合误当成大量独立训练。')
    p('材料与贡献边界','h1')
    p('环境、规则策略和 PPO 优化器采用开源实现；新增工作为实验组织、评估指标、种子隔离、扰动场景、决策遥测、动画记录与结果分析。代码、实验执行和本稿均使用 AI 辅助。成员姓名已确认，学号和实际分工尚未提供；本稿不将 AI 执行过程描述为成员已经完成的个人实践。提交前两位成员应复核代码与演示，补入真实分工及本人分析。')
    p('一、问题定义与评价目标','h1')
    p('着陆器从上方出发，受到重力、随机初始冲量、发动机推力和接触动力学影响。控制器每步根据状态选择一个动作，目标是在有限时间内降低水平偏移和下降速度、稳定机身姿态，并进入平台区域。标准环境没有有限燃料箱，因此发动机惩罚体现的是动作使用成本，而不是燃料耗尽约束。')
    page()
    p('二、环境建模','h1')
    table([['要素','本项目设置'],['状态','x、y、vx、vy、角度、角速度、左腿触地、右腿触地，共 8 维'],['动作','0：关闭；1：左侧发动机；2：主发动机；3：右侧发动机'],['动力学','Gymnasium LunarLander-v3 / Box2D，离散动作，默认重力 -10'],['时间限制','每回合最多 1000 步；物理仿真频率 50 Hz'],['标准训练','无风，不加入观测噪声，保留原始奖励与观测']],[78,405])
    p('状态的前四项经过环境缩放，其中速度值不是直接以 m/s 表示；姿态角以弧度表示。角速度项也经过缩放。左右触地值是 0/1。四个动作互斥，每步不能同时点火主发动机和侧向发动机。侧向动作通过推力和力矩共同改变位置与姿态，因此不能简单等同为“向左移动”或“向右移动”。')
    p('2.1 奖励机制','h2')
    p('环境先定义状态势函数：\nΦ(s) = -100√(x²+y²) - 100√(vx²+vy²) - 100|θ| + 10cL + 10cR。\n普通步骤的奖励为势函数变化 Φ(s[t+1])-Φ(s[t])，再减去发动机成本：主发动机每步 0.30，侧向发动机每步 0.03。')
    p('这意味着“更靠近目标”“速度更小”“姿态更直”和“脚接触地面”的变化受到鼓励。双腿接触奖励并不是停在地面后每步无限获得 20 分。机体碰撞或水平越界时，环境把终止步奖励设为 -100；机体进入休眠状态时设为 +100。终止奖励覆盖当步已计算的 shaping 和发动机扣分，不能再把 +100 叠加一次。以上细节依据本次安装版本的 step 源码核对。')
    p('2.2 三种成功口径','h2')
    table([['口径','实现与解释'],['稳定着陆','自然终止且机体休眠，无机体碰撞、无水平越界。它可以发生在目标区外。'],['目标区着陆','满足稳定着陆，且机体中心位于平台横向边界内、双腿均触地。平台条件针对机体中心，并非逐个检测脚的位置。'],['回报 ≥ 200','仅按回合总回报阈值统计，是得分口径，不能替代物理着陆条件。'],['超时','1000 步截断；即使得分较高，也不记为稳定着陆。']],[90,393])
    p('发动机成本代理定义为 0.30×主机动作次数+0.03×侧机动作次数。该量用于比较动作使用情况，既不是实际燃料质量，也不严格等于总回报中被扣除的分数，因为终止步奖励有覆盖逻辑。')
    page()
    p('三、PPO 算法与实现','h1')
    p('3.1 从状态到动作','h2')
    p('Actor 通过两层各 64 单元的 Tanh 网络输出四个动作的分类分布；Critic 使用独立的两层 64 单元网络预测 V(s)。训练时按分布采样，以保留探索；验证、测试和演示均选择概率最大的动作（deterministic=True）。因此训练日志的随机策略回报与测试的确定性策略回报并不应被当成同一统计量。')
    p('3.2 优势估计与时间边界','h2')
    p('一步 TD 残差为 δ[t] = r[t] + γ V(s[t+1]) - V(s[t])。GAE 用多步残差的衰减和估计优势：A[t] = Σ(γλ)^l δ[t+l]。优势衡量某动作相对当前价值估计表现更好还是更差。真正的终止不应继续 bootstrap；时间上限属于截断，仍需利用终端观测估计后续价值。跨回合重置时不能把下一个初始状态接进上一回合。')
    p('本项目使用 SB3 的 rollout buffer 和 TimeLimit 处理，而非自行覆盖 done 信号。针对“1 步时间上限是否只触发 truncated”的检查已运行通过。优势标准化由 SB3 完成；训练数据不做观测或奖励标准化。')
    p('3.3 PPO clipped objective','h2')
    p('令 ρ[t] = πθ(a[t]|s[t]) / πold(a[t]|s[t])，PPO 的策略目标为：\nLclip = E[min(ρ[t]A[t], clip(ρ[t], 1-ε, 1+ε)A[t])]，本项目 ε=0.2。\n当 A>0 时，过度提高该动作的概率不再得到更多目标收益；当 A<0 时，过度降低概率也受到类似限制。Clipping 不等于将所有新旧策略概率比硬性限制在区间内，也不保证每轮真实回报一定上升。')
    p('优化器最小化负策略目标，加上 0.5 倍价值均方误差，减去熵系数乘以策略熵。标准实验熵系数为 0.01，对照实验为 0。每收集一批新数据后做 4 轮 minibatch 更新，再用新策略重新采样；不使用 DQN 式长期 replay buffer。')
    p('3.4 选择 PPO 的理由与边界','h2')
    p('该任务是连续状态、离散动作控制，PPO 可直接学习随机策略，现成实现便于重点检查实验与决策行为。小型 MLP 可在 CPU 上运行。代价是 on-policy 数据利用率有限，且超参数、种子和检查点都可能影响结果。本项目没有实测 DQN、SAC 等算法，因此不宣称 PPO 相对这些算法更优。')
    page()
    p('四、实验方案与复现设置','h1')
    table([['设置','取值'],['标准训练种子','42、43、44'],['熵奖励对照','种子 42，ent_coef=0；其他参数不变'],['单次交互预算','1,048,576 步，共 64 个 rollout 批次'],['并行环境与批量','16 个环境，n_steps=1024，batch_size=64，n_epochs=4'],['折扣与 GAE','γ=0.999，λ=0.98'],['优化','学习率 0.0003，clip_range=0.2，vf_coef=0.5，max_grad_norm=0.5'],['模型选择','每 65,536 步评估 10 个固定验证种子，保存验证平均回报最高的权重'],['验证 / 测试 / 演示','10000–10009 / 20000–20099 / 30000 起'],['运行环境',f"Python {cfg['python']}；Gymnasium {cfg['versions']['gymnasium']}；SB3 {cfg['versions']['stable-baselines3']}；PyTorch {cfg['versions']['torch']}；CPU"]],[120,363])
    p('超参数起点取自 RL Baselines3 Zoo 的 LunarLander-v3 PPO 配置，单次训练预算调整为 rollout 长度的整数倍。16 个环境由 DummyVecEnv 在单个训练进程内顺序步进；“16 环境”不代表 16 个独立 CPU 进程。四组实验由独立进程同时运行，每个进程将 Torch 线程数设为 1。')
    p('4.1 基准与泛化场景','h2')
    p('随机基准在四个动作中等概率选择。规则基准直接调用官方 heuristic：根据位置和速度生成目标倾角与目标高度，再用比例/阻尼形式选择发动机。其规则由人设计，不经过本项目训练，也不能算作学习算法。')
    p('每个已选模型和两种基准在三种场景各测试 100 回合，共 1800 回合。标准场景沿用训练环境；风场景开启 wind_power=15、turbulence_power=1.5；噪声场景仅对策略输入的前六个观测值加入独立高斯噪声 N(0,0.03²)，触地指示不加噪声。噪声幅度定义在环境缩放后的坐标中。测试期间不再更新权重。')
    p('4.2 防止评估偏差','h2')
    p('所有策略使用相同测试种子形成配对，但动作改变后轨迹会自然分叉，因此不是相同状态序列。验证集的固定种子会影响检查点选择，验证最好成绩不能当成最终性能。测试集不参与 checkpoint 选择。视频采用独立演示种子，并明确视频是单回合案例，不能替代整体统计。')
    page()
    p('五、训练过程与模型选择','h1')
    fig('learning_curve.png')
    table([['运行','最优验证步数','最优验证回报','末次验证回报','运行分钟'],*[[LABELS[n],best[n]['timesteps'],f"{best[n]['mean_return']:.1f}",f"{histories[n].iloc[-1].mean_return:.1f}",f"{complete[n]['elapsed_seconds']/60:.1f}"] for n in histories]],[110,95,95,95,88])
    p('早期检查点确实出现了性能回落：四组实验在 131,072 步时的验证均值均低于各自 65,536 步时的均值。这是本次执行观察到的现象，支持“回报改善并不单调”的判断。它不能单独证明某一个超参数导致退化，可能同时涉及探索分布变化、价值估计误差和有限验证样本。')
    p('训练保留 progress.csv、各环境 monitor 日志、16 次验证的逐回合数据、best_model.zip 与 final_model.zip。正式评估使用验证最优模型，而不是强行采用训练终点。若最优权重来自较早阶段，也按既定规则保留，不因测试结果进行后选。')
    p('有效检查包括：固定种子轨迹重放、动作成本重算、时间上限截断、风与噪声种子重放，以及开启渲染与不渲染的物理结果一致性。检查通过说明这些已测试条件下实现行为符合预期，并不等同于证明所有环境状态都无误。')
    page()
    p('六、独立标准测试结果','h1')
    table([['策略','平均回报 ± SD','稳定着陆','目标区着陆','≥200 分'],*[[LABELS[n],f"{s[n,'nominal']['mean_return']:.1f} ± {s[n,'nominal']['std_return']:.1f}",pct(s[n,'nominal']['success_rate']),pct(s[n,'nominal']['pad_success']),pct(s[n,'nominal']['return_ge_200'])] for n in LABELS]],[114,120,83,83,83])
    p('每行包含 100 个测试回合。表中 SD 是该固定模型在回合之间的样本标准差，不能解释为不同训练种子的波动。')
    fig('test_returns.png')
    p(f"三个标准 PPO 种子均值汇总为 {agg['nominal']['mean_of_seed_means']:.1f} ± {agg['nominal']['sd_of_seed_means']:.1f}（均值±跨种子样本标准差，n=3）。PPO 42 相对规则策略的配对回报差为 {paired['nominal']['mean_difference']:.1f}，按测试种子重采样的 bootstrap 95% 区间为 [{paired['nominal']['bootstrap_ci95'][0]:.1f}, {paired['nominal']['bootstrap_ci95'][1]:.1f}]。这个区间只反映这两个固定策略在测试回合上的差异，未包含重新训练带来的不确定性。")
    p(f"与规则策略相比，标准 PPO 的三种子平均目标区着陆率提高了 {100*(agg['nominal']['mean_pad_success']-h['pad_success']):.1f} 个百分点。PPO 42 的主机使用次数由规则策略的 {h['main_steps']:.1f} 增至 {a['main_steps']:.1f}，因此本次收益主要体现为任务完成质量，不能描述为更省燃料。")
    p('PPO 42 的配对回报差区间包含 0，因此不能仅凭该固定模型的回报均值，宣称对规则策略存在明确的回报优势。目标区着陆率的提高与回报均值的统计证据是不同问题，应分别解读。')
    page()
    p('6.1 成功率与发动机使用','h2')
    fig('success_metrics.png')
    table([['策略','主机步数','侧机步数','平均回合步数','超时率'],*[[LABELS[n],f"{s[n,'nominal']['main_steps']:.1f}",f"{s[n,'nominal']['side_steps']:.1f}",f"{s[n,'nominal']['length']:.1f}",pct(s[n,'nominal']['timeout'])] for n in LABELS]],[143,85,85,85,85])
    p(f"PPO 42 的稳定着陆率为 {pct(a['success_rate'])}，Wilson 95% 区间为 [{pct(a['success_ci_low'])}, {pct(a['success_ci_high'])}]；目标区着陆率为 {pct(a['pad_success'])}。两种口径的差为 {100*(a['success_rate']-a['pad_success']):.1f} 个百分点，代表“安全停住”和“完成目标区着陆”可能不同。")
    p('发动机使用更少并不天然代表更好的控制：随机策略可能因为很快坠毁而消耗少，较长悬停也可能累积很多主机动作。应同时阅读回合长度、最终状态、着陆率和回报。当前项目未在相同成功条件下匹配比较燃料效率，因此不把总体动作次数的差异解释成同等着陆质量下的节能收益。')
    page()
    p('七、扰动测试与熵奖励对照','h1')
    fig('robustness.png')
    table([['场景','三种子平均回报','跨种子 SD','平均稳定着陆','平均目标区着陆'],*[[{'nominal':'标准','wind':'风与湍流','noise':'观测噪声'}[k],f"{v['mean_of_seed_means']:.1f}",f"{v['sd_of_seed_means']:.1f}",pct(v['mean_success_rate']),pct(v['mean_pad_success'])] for k,v in agg.items()]],[90,105,90,99,99])
    p('上述泛化测试沿用标准环境训练出的权重。风使外部受力发生变化；观测噪声使策略看到的状态与真实物理状态不同。两者不是同一种难度，数值幅度也不能直接相互比较。风的内部相位没有出现在 8 维观测中，开启风后控制器面对额外的未观测动态。')
    p(f"风场景使三个 PPO 模型的平均稳定着陆率从 {pct(agg['nominal']['mean_success_rate'])} 降至 {pct(agg['wind']['mean_success_rate'])}，平均目标区着陆率从 {pct(agg['nominal']['mean_pad_success'])} 降至 {pct(agg['wind']['mean_pad_success'])}。具体看 PPO 42，其风场景稳定着陆率为 {pct(s['ppo_seed42','wind']['success_rate'])}，规则策略为 {pct(s['heuristic','wind']['success_rate'])}。标准环境上的高成功率不能据此推广为对强外部受力的可靠控制。")
    p(f"噪声场景中，PPO 三种子平均回报为 {agg['noise']['mean_of_seed_means']:.1f}，相对标准场景变化 {agg['noise']['mean_of_seed_means']-agg['nominal']['mean_of_seed_means']:+.1f}。PPO 42 的稳定着陆率却由 {pct(a['success_rate'])} 变为 {pct(s['ppo_seed42','noise']['success_rate'])}。有限幅度噪声并不一定使每个指标同步变差，也不能由这一个强度推断“噪声有益”；本次结果只表明均值与尾部失败需要一起观察。")
    page()
    p('7.1 单种子对照：移除熵奖励','h1')
    p(f"固定训练种子 42，标准 PPO 的测试回报为 {a['mean_return']:.1f}，无熵奖励对照为 {no['mean_return']:.1f}，差值（无熵减标准）为 {no['mean_return']-a['mean_return']:.1f}；稳定着陆率分别为 {pct(a['success_rate'])} 和 {pct(no['success_rate'])}。两者都使用各自验证最优检查点，比较的是同样预算与选择规则下的最终方案，而不是同一步数权重的纯局部效应。")
    p('熵奖励的作用是鼓励保留动作分布的多样性，可能帮助探索，也可能延迟确定性控制。此次仅有一个配对训练种子，且策略早期分化后将采样不同轨迹，因此不能将差异推广为“熵奖励必然提高/降低效果”。若继续研究，应增加多个配对训练种子，再比较学习速度、固定步数性能和最终测试表现。')
    table([['场景','标准 PPO 42 回报','无熵奖励回报','稳定着陆率（标准 / 无熵）'],*[[{'nominal':'标准','wind':'风与湍流','noise':'观测噪声'}[k],f"{s['ppo_seed42',k]['mean_return']:.1f}",f"{s['ppo_noentropy_seed42',k]['mean_return']:.1f}",pct(s['ppo_seed42',k]['success_rate'])+' / '+pct(s['ppo_noentropy_seed42',k]['success_rate'])] for k in ['nominal','wind','noise']]],[90,115,115,163])
    p('对照同时给出了不同测试分布下的表现。某一方案可能在标准场景得分略低、在风场景稳定着陆率更高，反映指标与测试条件都会改变排序。这是本次单个配对种子的经验结果，不能解释为关闭熵奖励必然改善泛化。')
    page()
    p('八、着陆动画与决策过程','h1')
    trace_result=json.loads((ROOT/'demo'/'ppo_seed42_nominal_30000_result.json').read_text())
    p(f"主展示采用标准 PPO 42、演示种子 30000。该回合实际总回报为 {trace_result['total_return']:.1f}，长度为 {trace_result['length']} 步，稳定着陆标志为 {trace_result['success']}，目标区着陆标志为 {trace_result['pad_success']}。演示是预先指定种子的单回合记录，未将挑出的最好视频当作总体成功率。")
    fig('decision_trace.png')
    p('读图时先看水平位置 x 的偏离，再看垂直速度 vy 与姿态角：接近地面时，主机点火需要减缓下降，同时侧向发动机调整角速度与水平位置。两类发动机不能同一步同时开启，策略只能在时间上交替使用。图中的动作突变是离散控制本身的特征。')
    contact=trace_result['first_contact_step']
    if contact is not None:
        p(f"该回合首次触地发生在第 {contact} 步（约 {contact/50:.2f} 秒），触地前一观测的 vy 为 {trace_result['first_contact_vy']:.3f}（环境缩放值）。主机累计 {trace_result['main_steps']} 步，侧机累计 {trace_result['side_steps']} 步。这些值取自逐步轨迹；它们描述动作与状态的对应，不能反推神经网络具备人类式的显式阶段规划。")
    p('演示脚本显示发动机动作、当前回报、水平位置、垂直速度和姿态角。课堂先运行已保存模型，再切换规则基准或风场景。录制视频是备用材料，断网时可直接播放。完整 trace.csv 允许暂停后逐步核对，模型权重可在本地重新运行。')
    p('8.1 一个实际的目标区外着陆案例','h2')
    all_episodes=pd.read_csv(ROOT/'results'/'episodes.csv')
    e=all_episodes[(all_episodes.policy=='heuristic')&(all_episodes.scenario=='nominal')&(all_episodes.seed==20000)].iloc[0].to_dict()
    p(f"规则策略在标准测试种子 20000 上取得 {e['total_return']:.1f} 分，稳定着陆标志为 {e['success']}，目标区着陆标志为 {e['pad_success']}，最终水平位置 x={e['final_x']:.3f}，姿态角={e['final_angle']:.3f}。该案例说明：终止奖励 +100 和机体休眠并不能充分证明着陆器位于平台。这个发现来自环境条件与实际轨迹核查，而不是人为更改失败标签。")
    page()
    p('九、发现、局限与后续方向','h1')
    p('第一，评价指标必须对应任务目标。总回报综合了接近、减速、姿态、发动机与终止奖励，但无法直接替代目标区内稳定着陆。项目保留多种口径和逐回合证据，便于解释“分数较高但并未完成目标”的情况。')
    p('第二，PPO 学习曲线并不单调。早期下降和不同种子之间的差异均被保留，模型选择在独立验证种子上完成。三个训练种子只提供有限的重复证据，不足以精确估计所有初始化和环境随机性的分布。')
    p('第三，规则策略是有价值的基准。只有与一个能理解位置、速度及姿态的控制器比较，才能判断学习策略的收益和局限。随机策略主要用于确认任务具有挑战性，击败随机动作本身不等于获得高质量着陆控制。')
    p('第四，扰动测试是对标准训练分布的扩展，不是现实月球飞行验证。Box2D 是二维刚体仿真，动力学、传感器误差和接触模型均有简化；标准环境的无限燃料与真实飞行限制差异明显。环境中的风场只是控制鲁棒性压力测试，不表示月球存在大气风。')
    p('下一步可做多种子熵系数实验，在固定交互预算下比较学习曲线；可用训练时随机风力与观测噪声检验 domain randomization，但应另留未参与调参的扰动强度测试集；还可把目标区约束纳入自定义奖励或终止条件，再与原奖励对照。上述方向尚未执行，不作为本次成果。')
    p('个人复核与分工说明','h1')
    p('本次材料提供可复核的实验链条，但成员的独立理解与实际贡献需由本人确认。学号、真实分工和个人分析应在提交前补齐；附带的汇报分段属于建议安排，不是对已经发生的工作分工的声明。AI 参与了代码生成、运行组织、数据分析和文稿初稿；成员应依课程要求检查正确性并如实披露使用范围。')
    p('复现与证据索引','h1')
    table([['证据','文件'],['实验定义与依赖','runs/*/config.json；requirements.txt'],['训练与模型选择','progress.csv、monitor/、validation.csv、validation_*.csv、best_checkpoint.json'],['权重','runs/*/best_model.zip；final_model.zip'],['最终评估','results/episodes.csv；summary.csv；analysis.json'],['演示与决策','demo/*.mp4；*_trace.csv；*_result.json'],['实现检查','test_project.py；checks.txt']],[125,358])
    page()
    p('参考资料','h1')
    references=[
    '[1] Farama Foundation. Gymnasium Lunar Lander documentation. https://gymnasium.farama.org/environments/box2d/lunar_lander/',
    '[2] Farama Foundation. Gymnasium LunarLander source (v1.4.0). https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/box2d/lunar_lander.py',
    '[3] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347. https://arxiv.org/abs/1707.06347',
    '[4] Stable-Baselines3. PPO documentation. https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html',
    '[5] RL Baselines3 Zoo. PPO hyperparameters, LunarLander-v3. https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml',
    '[6] 课程材料：强化学习与智能决策（2026 秋），Course Project，项目 7 及提交要求。',
    '线上文档核对日期：2026 年 11 月 28 日。环境实现与依赖版本以随包 config.json 为准；在线 master 文档可能继续变化。'
    ]
    for ref in references: p(ref,'small')
    def footer(canvas,doc):
        canvas.setFont('Hei',8);canvas.setFillColor(colors.black)
        canvas.drawString(56,30,'LunarLander 自动着陆系统  |  孙家桢、金珂琪')
        canvas.drawRightString(A4[0]-56,30,str(doc.page))
    doc=SimpleDocTemplate(str(ROOT/'项目报告.pdf'),pagesize=A4,leftMargin=56,rightMargin=56,topMargin=48,bottomMargin=48,title='LunarLander 自动着陆系统',author='孙家桢、金珂琪')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    css='body{max-width:900px;margin:40px auto;font-family:Arial,SimHei,sans-serif;color:black;line-height:1.75}table{border-collapse:collapse;width:100%;margin:16px 0}td{padding:8px;border-bottom:1px solid #bbb}tr:first-child{background:#eee}img{width:100%}hr{border:0;margin:36px 0}@media print{body{margin:0}hr{break-before:page}}'
    (ROOT/'report_source.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>LunarLander 项目报告</title><style>'+css+'</style><body>'+''.join(web)+'</body></html>',encoding='utf-8')

if __name__=='__main__': main()
