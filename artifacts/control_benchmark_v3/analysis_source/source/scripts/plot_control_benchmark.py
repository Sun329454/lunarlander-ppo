"""Export the complete wind grid; Chinese SimHei, Western Arial, black text."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.colors import LinearSegmentedColormap

from lunarlander.study_full_pipeline import read
from lunarlander.study_probe import sha
from scripts.report_control_benchmark import NAMES


def main(out):
    out=Path(out);p=read(out/'protocol.json');c=read(out/'control_protocol.json')
    if read(out/'test_completed.json')['sha256']!=sha(out/'test.csv'):raise ValueError('Test data changed')
    data=pd.read_csv(out/'test.csv');arms=c['evaluated_stages']+list(c['controls'])
    grids=[tuple(g) for g in p['grid']]
    values=data.groupby(['arm','wind','turb']).success.mean().unstack(['wind','turb']).reindex(index=arms,columns=grids)*100
    if values.isna().any().any():raise ValueError('Missing heatmap cell')
    fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    fontManager.addfont('C:/Windows/Fonts/arial.ttf')
    chinese=FontProperties(family=['Arial','SimHei'])
    western=FontProperties(fname='C:/Windows/Fonts/arial.ttf')
    plt.rcParams.update({'font.family':'Arial','text.color':'black','axes.labelcolor':'black',
                         'xtick.color':'black','ytick.color':'black','axes.edgecolor':'black','axes.unicode_minus':False})
    fig,ax=plt.subplots(figsize=(15,6.5))
    cmap=LinearSegmentedColormap.from_list('light_success',['#fff5ee','#e5eff6','#90bed7'])
    image=ax.imshow(values.to_numpy(),vmin=0,vmax=100,cmap=cmap,aspect='auto')
    ax.set_xticks(range(len(grids)),[f'{w}/{t}' for w,t in grids],fontproperties=western,fontsize=10)
    ax.set_yticks(range(len(arms)),[NAMES[a] for a in arms],fontproperties=chinese,fontsize=10)
    ax.set_xlabel('横风强度 / 转矩扰动强度',fontproperties=chinese,fontsize=12,labelpad=10)
    for i in range(len(arms)):
        for j in range(len(grids)):
            ax.text(j,i,f'{values.iloc[i,j]:.1f}',ha='center',va='center',color='black',fontproperties=western,fontsize=8)
    ax.set_title('统一种子下各控制方案的着陆成功率',fontproperties=chinese,fontsize=19,pad=20,color='black')
    bar=fig.colorbar(image,ax=ax,fraction=.025,pad=.025)
    bar.set_label('成功率（%）',fontproperties=chinese,color='black',fontsize=11)
    bar.ax.tick_params(colors='black')
    fig.subplots_adjust(left=.35,right=.94,top=.88,bottom=.18)
    fig.text(.035,.065,'资料来源：LunarLander 实验数据',fontproperties=chinese,fontsize=10,color='black')
    note='注：每格为五个训练种子、同一组 100 个环境种子的平均；统一高摩擦与自然平台停稳判据。'
    if p['smoke']:note='注：短流程检查，缩减训练与测试规模，不作为正式性能结论。'
    fig.text(.035,.025,note,fontproperties=chinese,fontsize=9,color='black')
    fig.savefig(out/'wind_grid.png',dpi=180,facecolor='white')
    fig.savefig(out/'wind_grid.pdf',facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();main(a.output)
