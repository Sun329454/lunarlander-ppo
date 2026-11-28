// Callback for the saved Artifact Session deck. Numerical content comes from slides_data.json.
export async function addMethods({presentation}) {
  const specs=[
    ['LunarLander 自动着陆系统',['强化学习与智能决策 · 项目 7','孙家桢  金珂琪']],
    ['研究问题',['如何协调位置、速度和姿态，使着陆器进入目标区域？','比较 PPO、随机动作和官方规则策略。','考察训练随机性、熵奖励，以及风和观测噪声。']],
    ['状态与动作',['状态：x、y、vx、vy、姿态角、角速度、左右腿触地，共 8 维。','动作：0 关闭，1 左侧发动机，2 主发动机，3 右侧发动机。','位置和速度是环境缩放值，不能直接解释成米或米/秒。']],
    ['奖励与着陆口径',['奖励包含距离、速度、姿态和触地状态的变化。','每步主发动机扣 0.30，侧向发动机扣 0.03。','稳定着陆、目标区着陆、回报达到 200 分分别统计。','环境允许停在目标区之外，单看分数会遗漏任务目标。']],
    ['PPO 如何更新策略',['Actor 输出 4 个动作的概率，Critic 估计状态价值。','用轨迹计算 GAE 优势，再对同批数据进行多轮更新。','概率比 r = 新策略概率 / 采样策略概率。','最大化 min(rA, clip(r, 0.8, 1.2)A)，限制过度更新的收益。']],
    ['实验设计',['标准 PPO：训练种子 42、43、44，各 1,048,576 步。','对照：种子 42 关闭熵奖励，其余参数保持一致。','每 65,536 步，在固定 10 个验证回合上选择模型。','最终测试：新种子 20000–20099，每策略、每场景 100 回合。']],
    ['训练参数',['16 个环境，每个环境采样 1024 步。','每轮 16384 条样本，batch size 64，更新 4 个 epoch。','γ = 0.999，GAE λ = 0.98，学习率 0.0003。','Actor 和 Critic 各两层 64 单元，Tanh 激活。','标准熵系数 0.01；参考 RL Baselines3 Zoo 配置。']]
  ];
  for(const [title,lines] of specs){
    const s=presentation.slides.add({width:1280,height:720});s.background.fill='#FFFFFF';
    const t=s.shapes.add({geometry:'textbox',position:{left:70,top:55,width:1140,height:90}});
    t.text=title;t.text.style={typeface:'SimHei',fontSize:44,bold:true,color:'#000000'};
    lines.forEach((line,i)=>{const b=s.shapes.add({geometry:'textbox',position:{left:78,top:175+i*88,width:1110,height:78}});b.text=line;b.text.style={typeface:'SimHei',fontSize:28,color:'#000000'};});
  }
}

export async function addResults({presentation,input}) {
  const names=['random','heuristic','ppo_seed42','ppo_seed43','ppo_seed44','ppo_noentropy_seed42'];
  const labels=['随机策略','规则策略','PPO 42','PPO 43','PPO 44','PPO 无熵奖励'];
  const short=['Random','Rule','PPO 42','PPO 43','PPO 44','No entropy'];
  const colors=['#376A9C','#708C6D','#AA7840','#777777'];
  const find=(n,sc='nominal')=>input.summary.find(x=>x.policy===n&&x.scenario===sc);
  const percent=x=>(100*x).toFixed(0)+'%';
  const text=(s,t,left,top,width,height,size=28,typeface='SimHei')=>{
    const sh=s.shapes.add({geometry:'textbox',position:{left,top,width,height}});
    sh.text=t;sh.text.style={typeface,fontSize:size,color:'#000000'};return sh;
  };
  const slide=(title,notes)=>{
    const s=presentation.slides.add({width:1280,height:720});s.background.fill='#FFFFFF';
    const t=text(s,title,70,48,1140,82,44);t.text.style={typeface:'SimHei',fontSize:44,bold:true,color:'#000000'};s.speakerNotes.text=notes;return s;
  };
  const source=s=>{text(s,'资料来源：',78,662,130,30,20);text(s,'Gymnasium',205,662,240,30,20,'Arial');};
  const axis={textStyle:{typeface:'Arial',fontSize:19,fill:'#000000'},line:{fill:'#000000',width:1},majorGridlines:null};
  const chart=(s,type,categories,series,extra={})=>s.charts.add(type,{
    position:{left:90,top:150,width:1090,height:450},categories,series,hasLegend:true,
    legend:{position:'bottom',textStyle:{typeface:'Arial',fontSize:20,fill:'#000000'}},
    xAxis:{...axis},yAxis:{...axis,title:{text:'Return',textStyle:{typeface:'Arial',fontSize:20,fill:'#000000'}}},
    lineOptions:{smooth:false},chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',...extra});
  let s=slide('验证回报随训练步数的变化','约 1 分钟。每点 10 个固定验证回合。注意早期退化、种子差异。来源：artifacts/runs/*/validation.csv。');
  const runs=names.slice(2);
  chart(s,'line',input.validation.ppo_seed42.map(x=>String(Math.round(x.timesteps/1000))),runs.map((n,i)=>({name:short[i+2],values:input.validation[n].map(x=>x.mean_return),smooth:false,line:{fill:colors[i],width:2},marker:{symbol:'none'}})),{xAxis:{...axis,tickLabelPosition:'low',title:{text:'Environment steps (k)',textStyle:{typeface:'Arial',fontSize:20,fill:'#000000'}}},yAxis:{...axis,min:-400,max:300,crossesAt:-400,title:{text:'Return',textStyle:{typeface:'Arial',fontSize:20,fill:'#000000'}}}});
  text(s,'注：每个点为 10 回合均值；检查点仅按验证回报选择。',78,615,1100,35,23);source(s);
  s=slide('独立标准测试结果','约 1 分钟。每行 100 回合。SD 为固定模型回合间波动；三种子模型不能混成 300 次训练。来源：artifacts/results/summary.csv。');
  const values=[['策略','回报均值 ± SD','稳定着陆','目标区着陆','≥200 分'],...names.map((n,i)=>{const v=find(n);return [labels[i],v.mean_return.toFixed(1)+' ± '+v.std_return.toFixed(1),percent(v.success_rate),percent(v.pad_success),percent(v.return_ge_200)];})];
  const tb=s.tables.add({rows:values.length,columns:5,left:75,top:155,width:1130,height:390,columnWidths:[250,280,200,200,200],values});
  tb.cells.block({row:0,column:0,rowCount:values.length,columnCount:5}).assign({fill:'#FFFFFF',textStyle:{typeface:'SimHei',fontSize:25,color:'#000000'},margins:{left:10,right:10,top:8,bottom:8}});
  tb.cells.block({row:0,column:0,rowCount:1,columnCount:5}).assign({fill:'#EEEEEE',textStyle:{bold:true,color:'#000000'}});
  const ag=input.analysis.three_seed_aggregate.nominal;
  text(s,`三种子平均回报：${ag.mean_of_seed_means.toFixed(1)}；种子均值的 SD：${ag.sd_of_seed_means.toFixed(1)}`,78,585,1100,50,28);source(s);
  s=slide('成功率取决于评价口径','约 40 秒。Stable 为稳定休眠且无碰撞和越界，Pad 还要求中心在平台范围且双腿接触，Score200 仅表示回报阈值。');
  chart(s,'bar',short,[['success_rate','Stable','#376A9C'],['pad_success','Pad','#708C6D'],['return_ge_200','Score200','#AA7840']].map(([key,name,fill])=>({name,fill,values:names.map(n=>100*find(n)[key])})),{barOptions:{direction:'column',grouping:'clustered'},yAxis:{...axis,min:0,max:100,title:{text:'Rate (%)',textStyle:{typeface:'Arial',fontSize:20,fill:'#000000'}}}});
  text(s,'Stable：稳定着陆；Pad：目标区着陆；Score200：回报达到 200。',78,615,1120,35,23);source(s);
  s=slide('标准训练后的扰动测试','约 1 分钟。三场景各 100 回合。风与噪声没有参与训练或模型选择。风是仿真压力测试，不是月球气象。');
  chart(s,'line',['Nominal','Wind','Noise'],['heuristic',...runs.slice(0,3)].map((n,i)=>({name:n==='heuristic'?'Rule':n.replace('ppo_seed','PPO '),values:['nominal','wind','noise'].map(sc=>find(n,sc).mean_return),smooth:false,line:{fill:colors[i],width:2},marker:{symbol:'circle',size:5,fill:colors[i]}})));
  text(s,'注：风强度 15、湍流 1.5；前六维观测噪声标准差 0.03。',78,615,1100,35,23);source(s);
  s=slide('熵奖励的单种子对照','约 40 秒。同种子、同预算，仅改变熵系数。各自用验证最优模型，不能泛化为确定因果关系。');
  const a=find('ppo_seed42'),b=find('ppo_noentropy_seed42');
  [
    '种子 42；相同训练预算与验证选择规则。',
    `熵系数 0.01：平均回报 ${a.mean_return.toFixed(1)}，稳定着陆 ${percent(a.success_rate)}。`,
    `熵系数 0：平均回报 ${b.mean_return.toFixed(1)}，稳定着陆 ${percent(b.success_rate)}。`,
    '只有一个配对训练种子，结果属于探索性证据。',
    '熵奖励改变探索，也改变随后采样到的轨迹。'
  ].forEach((t,i)=>text(s,t,78,175+i*78,1110,68,29));source(s);
  s=slide('模型运行与发动机决策演示','约 2 分 50 秒。运行 python -m lunarlander.demo --policy ppo_seed42 --seed 30000。可用 artifacts/demos/index.html 视频备用，接着演示规则策略在 seed 20000 的平台外停靠。');
  s.images.add({path:input.frame,position:{left:72,top:158,width:580,height:464}});
  const d=input.demo;
  [
    '模型：PPO 42；种子：30000',
    `回报 ${d.total_return.toFixed(1)}；${d.length} 步`,
    `稳定着陆 ${d.success?'是':'否'}；目标区 ${d.pad_success?'是':'否'}`,
    '观察主机减速、侧机姿态修正，',
    '并对照逐步状态和动作记录。',
    '单次动画不替代总体统计。'
  ].forEach((t,i)=>text(s,t,695,170+i*65,510,58,27));source(s);
  s=slide('发现与局限','约 1 分钟。说明真实性、来源和个人复核边界。完整来源与代码在压缩包。');
  [
    '得分、稳定停住和进入目标区，需要分别评价。',
    '训练曲线存在回落，三个种子仍是有限重复。',
    '风与观测噪声只覆盖有限的扰动条件。',
    '二维仿真、无限燃料等设定限制现实推广。',
    '使用开源算法库与 AI 辅助；成员需完成本人复核。'
  ].forEach((t,i)=>text(s,t,78,170+i*83,1110,73,29));
  s=slide('参考资料与可复现材料','剩余时间简要指向代码、报告、运行记录和录像。不要把 AI 辅助执行过程表述为尚未发生的个人实践。');
  [
    'Gymnasium：环境、奖励、终止条件与官方规则策略。',
    'Schulman 等（2017）：Proximal Policy Optimization Algorithms。',
    'Stable-Baselines3：PPO 实现与使用文档。',
    'RL Baselines3 Zoo：LunarLander-v3 PPO 参数起点。',
    '随包提供代码、权重、逐回合数据、动画与复现命令。'
  ].forEach((t,i)=>text(s,t,78,170+i*83,1110,73,28));
  s.speakerNotes.text+='\nhttps://gymnasium.farama.org/environments/box2d/lunar_lander/\nhttps://arxiv.org/abs/1707.06347\nhttps://stable-baselines3.readthedocs.io/en/master/modules/ppo.html\nhttps://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml';
  return {slides:presentation.slides.items.length};
}
