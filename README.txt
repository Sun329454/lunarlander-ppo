项目 7：LunarLander 自动着陆系统
成员：孙家桢、金珂琪

一、文件说明
项目报告.pdf：中文项目报告。
课堂展示.pdf：可直接投屏的课堂展示材料。
report_source.html：可在浏览器阅读、打印和修改的报告源文档。
答辩与演示说明.txt：15 分钟汇报安排、现场命令、常见问题。
runs/：4 组独立训练的配置、学习日志、验证回合、模型权重。
results/：逐回合测试记录、汇总表、配对 bootstrap 和跨训练种子统计。
demo/：真实环境录制视频、状态动作轨迹、录制回合结果。
figures/：由原始实验数据生成的图。

二、依赖与安装
本次运行：Windows、Python 3.13、CPU。完整直接依赖版本见 requirements.txt。
当前机器已有环境位于本项目目录的上一级 .venv；在本目录可直接运行：
  ..\.venv\Scripts\python.exe demo.py --policy ppo_seed42 --seed 30000
该本机快捷方式只适用于当前工作区。将压缩包解压到其他位置时按下面方式安装。
建议使用 Python 3.13 创建独立环境：
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
Linux / macOS 激活后将下面的 python 替换为环境内解释器即可。
Box2D 2.3.10 在本次 Windows / Python 3.13 环境通过 wheel 安装成功。
其他平台若需要从源码构建 Box2D，须按 Gymnasium 官方说明安装编译工具。
报告、视频、CSV 可以直接打开，不必安装训练环境。
报告构建脚本采用 Windows 自带的 SimHei 和 Arial 字体；在其他系统重新制图、
构建报告前，需配置相应字体并修改字体路径。已交付 PDF 不依赖本机字体。
展示 PDF 保留已核对的页面渲染，在线文稿保留可编辑的文本、表格和图表。
build_slides.mjs 是 Artifact Session 的展示构建回调；先 addMethods，再 addResults，
后者接收 prepare_slides.py 生成的 results/slides_data.json。它不参与模型训练。

三、运行顺序（所有命令在本目录执行）
1. 检查环境、随机种子、截断处理和渲染一致性：
   python test_project.py
2. 使用随包权重现场演示，不重新训练：
   python demo.py --policy ppo_seed42 --seed 30000
3. 录制视频（25 fps，环境 50 fps，每两步取一帧，保留终止帧并停留一秒）：
   python demo.py --policy ppo_seed42 --seed 30000 --record
4. 风场景和规则策略演示：
   python demo.py --policy ppo_seed42 --scenario wind --seed 30000
   python demo.py --policy heuristic --seed 30000
5. 重做独立测试（会覆盖 results/ 中对应结果）：
   python evaluate.py --episodes 100 --seed-start 20000
6. 重新生成统计图和配对统计：
   python analyze.py
7. 重新生成报告：
   python build_report.py
8. 单独训练新的运行目录：
   python train.py --seed 42 --name reproduction_seed42 --steps 1048576
   训练脚本拒绝覆盖已有 config.json，保护已交付结果。
   evaluate.py 默认评估所有已完成运行，新模型会加入结果；若要精确复现原矩阵，
   请在全新目录中运行，或只保留原先四个已完成运行目录。
9. 从头复现原实验矩阵：在一份不含 runs/ 的代码副本中执行
   python run_experiments.py
   python evaluate.py
   python demo.py --policy ppo_seed42 --seed 30000 --record
   python analyze.py
   python build_report.py
   run_experiments.py 同时启动四个训练进程，内存有限时可依次运行 train.py。
   三个标准种子为 42、43、44，对照为 --seed 42 --entropy 0 --name ppo_noentropy_seed42。

四、实验口径
验证种子：10000–10009；测试种子：20000–20099；演示种子：30000 起。
相同测试种子用于策略间配对比较，但策略动作不同会导致状态轨迹不同。
验证每 65536 步执行一次，只按验证平均回报保存 best_model.zip。
final_model.zip 为训练终点；正式测试使用 best_model.zip。
标准 PPO 训练 3 个种子；无熵奖励对照只训练 1 个种子，不能据此作普遍因果结论。
训练与测试均保持 Gymnasium 原始奖励，不进行奖励重塑或观测标准化。
稳定着陆：自然终止、机体休眠、无机体碰撞和水平越界。
目标区着陆：稳定着陆且机体中心在平台横向范围内、双腿触地。
回报 >= 200 单独报告，不能代替上述物理口径。
fuel_penalty 是发动机命令的成本代理，不是物理燃料消耗；终止奖励会覆盖当步奖励。
风场景开启 wind_power=15、turbulence_power=1.5。
噪声场景仅对策略读到的前 6 个观测分量加入独立 N(0,0.03^2) 噪声。
CSV 中轨迹和最终状态保留真实环境状态，不保存被污染的策略输入。
Wilson 区间描述固定模型的回合成功率，不包含重新训练的不确定性。

五、外部资源与工作边界
环境及 heuristic 规则策略：Gymnasium / Farama Foundation，MIT 许可证。
PPO 核心算法：Stable-Baselines3，MIT 许可证；神经网络计算：PyTorch。
超参数起点：RL Baselines3 Zoo 的 LunarLander-v3 PPO 配置。
本项目新增实验矩阵、种子隔离、验证选择、着陆指标、鲁棒性测试、逐步遥测、
视频展示、图表与报告构建脚本。未使用下载的预训练权重。
算法核心使用开源库，没有声称从零实现 PPO。
网址和版本见报告与 runs/*/config.json。

六、AI 辅助与提交前核对
代码、实验运行、图表和文稿由 AI 辅助完成。日志记录的是本次实际运行，
不代表两位成员已经完成独立复核。两位成员应在提交前读懂代码、实际运行演示、
检查实验结论，并加入本人分析及真实分工。当前姓名已提供，学号尚未提供。
请在“提交前核对.txt”中完成身份、实际贡献及个人分析核对后再上传。
不要将本材料生成过程改写为未发生的个人探索经历。
