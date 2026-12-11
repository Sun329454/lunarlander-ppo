"""Export a compact scientific comparison using the recorded test data."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args()
    plt.rcParams.update({'font.family':['Arial','SimHei'],'font.size':11,
                         'axes.edgecolor':'black','axes.labelcolor':'black','text.color':'black',
                         'xtick.color':'black','ytick.color':'black','axes.unicode_minus':False})
    labels=[];values=[]
    for filename,name in [('episodes.csv','原有模型'),('fresh_episodes.csv','从头训练')]:
        d=pd.read_csv(a.study/filename)
        for filt,scene in [(d,'全风况'),(d.query('wind==20 and turb==2'),'强组合风')]:
            labels.append(name+'\n'+scene)
            values.append([100*filt[filt.arm==arm].success.mean() for arm in ('D0','constant','selected')])
    values=np.asarray(values)
    fig,ax=plt.subplots(figsize=(9,5.6))
    fig.subplots_adjust(left=.09,right=.99,top=.88,bottom=.22)
    x=np.arange(len(labels));width=.24
    for i,(name,color) in enumerate([('无补偿 PPO','#c8c8c8'),('旧常数基补偿','#8eacc2'),('新补偿方案','#496d8c')]):
        bars=ax.bar(x+(i-1)*width,values[:,i],width,label=name,color=color,edgecolor='black',linewidth=.6)
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=10,color='black')
    ax.set_title('不同策略下的目标区停稳率',pad=15)
    ax.set_ylabel('成功率（%）');ax.set_xticks(x,labels);ax.set_ylim(0,110)
    ax.set_yticks(range(0,101,20));ax.legend(loc='upper right',frameon=False,ncol=3)
    ax.spines[['top','right']].set_visible(False)
    fig.text(.02,.025,'资料来源：本项目独立测试\n注：原有模型 3 个训练种子，从头训练 5 个；各风况每模型测试 100 回合，两批分别比较。',fontfamily='SimHei',fontsize=10,color='black')
    fig.savefig(a.study/'comparison.png',dpi=200,bbox_inches='tight')
    fig.savefig(a.study/'comparison.pdf',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
