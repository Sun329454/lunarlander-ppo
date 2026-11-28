"""Package the completed project, preserving raw experiment evidence."""
import argparse
import hashlib
import html
import json
import zipfile
from pathlib import Path
from reportlab.pdfgen import canvas
from pypdf import PdfReader
from common import ROOT

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--slide-images',type=Path,required=True)
    a=p.parse_args()
    images=sorted(a.slide_images.glob('slide-*.png'),key=lambda x:int(x.stem.split('-')[-1]))
    assert len(images)==15, f'Expected 15 final slides, found {len(images)}'
    c=canvas.Canvas(str(ROOT/'课堂展示.pdf'),pagesize=(960,540))
    c.setTitle('LunarLander 自动着陆系统：课堂展示')
    c.setAuthor('孙家桢、金珂琪')
    for i,path in enumerate(images):
        c.drawImage(str(path),0,0,width=960,height=540)
        c.bookmarkPage(str(i));c.addOutlineEntry(f'Slide {i+1}',str(i))
        c.showPage()
    c.save()
    # Use the actual rendered slide pages so CJK glyphs match the verified viewer.
    videos=[('ppo_seed42_nominal_30000','PPO 标准环境：预先指定演示种子 30000'),
        ('ppo_seed42_wind_30000','PPO 风扰动：同一演示种子 30000'),
        ('heuristic_nominal_20000','规则策略：测试集目标区外停靠案例 20000')]
    blocks=[]
    for stem,label in videos:
        r=json.loads((ROOT/'demo'/f'{stem}_result.json').read_text())
        blocks.append(f'<section><h2>{label}</h2><video controls preload="metadata" src="{stem}.mp4"></video><p>回报 {r["total_return"]:.1f}；{r["length"]} 步；稳定着陆 {r["success"]}；目标区着陆 {r["pad_success"]}</p><p><a href="{stem}_trace.csv">逐步状态与动作 CSV</a></p></section>')
    css='body{font-family:Arial,SimHei,sans-serif;color:black;max-width:900px;margin:32px auto;line-height:1.6}video{width:100%;max-width:750px}section{margin-bottom:36px}a{color:black}'
    (ROOT/'demo'/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>着陆演示</title><style>'+css+'</style><h1>LunarLander 着陆演示</h1><p>资料来源：Gymnasium</p><p>以下视频来自随包模型的实际环境运行。0/1 为否/是。单回合用于解释行为，总体表现见报告的独立测试统计。</p>'+''.join(blocks)+'</html>',encoding='utf-8')
    (ROOT/'开始阅读.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>LunarLander 项目材料</title><style>'+css+'</style><h1>LunarLander 自动着陆系统</h1><p>孙家桢、金珂琪</p><ul><li><a href="项目报告.pdf">项目报告 PDF</a></li><li><a href="课堂展示.pdf">课堂展示 PDF（15 页）</a></li><li><a href="demo/index.html">离线着陆视频与动作记录</a></li><li><a href="report_source.html">可修改的报告 HTML</a></li><li><a href="README.txt">代码与运行说明</a></li><li><a href="答辩与演示说明.txt">15 分钟汇报安排与答辩备忘</a></li><li><a href="提交前核对.txt">提交前核对</a></li></ul><p>报告与展示使用实际实验数据。提交前请补充学号和真实分工，完成本人复核及个人分析。</p></html>',encoding='utf-8')
    for required in ['项目报告.pdf','课堂展示.pdf','README.txt','requirements.txt','results/episodes.csv']:
        assert (ROOT/required).exists(),required
    import pandas as pd
    e=pd.read_csv(ROOT/'results'/'episodes.csv')
    assert len(e)==1800 and len(e.groupby(['policy','scenario']))==18
    assert e.groupby(['policy','scenario']).size().eq(100).all()
    assert e.groupby(['policy','scenario']).seed.nunique().eq(100).all()
    assert not ((e.success==1)&((e.crashed==1)|(e.out_of_bounds==1))).any()
    assert (e.pad_success<=e.success).all()
    assert len(PdfReader(ROOT/'课堂展示.pdf').pages)==15
    report=PdfReader(ROOT/'项目报告.pdf')
    assert '孙家桢' in report.pages[0].extract_text()
    excluded_dirs={'.git','.venv','venv','__pycache__','.pytest_cache','.mypy_cache'}
    files=[x for x in ROOT.rglob('*') if x.is_file() and not (excluded_dirs & set(x.relative_to(ROOT).parts))
        and not x.name.startswith('train_') and x.name!='SHA256SUMS.txt']
    hashes='\n'.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+x.relative_to(ROOT).as_posix() for x in sorted(files))
    (ROOT/'SHA256SUMS.txt').write_text(hashes+'\n',encoding='utf-8')
    files.append(ROOT/'SHA256SUMS.txt')
    target=ROOT.parent/'项目7_LunarLander_孙家桢_金珂琪.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files: z.write(f,ROOT.name+'/'+f.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(target) as z: assert z.testzip() is None
    print(json.dumps({'archive':str(target),'bytes':target.stat().st_size,'files':len(files),'report_pages':len(report.pages),'slides':15,'test_episodes':len(e)},ensure_ascii=False))

if __name__=='__main__': main()
