import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="4",OMP_NUM_THREADS="4")
import numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT/'.deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
T=ROOT/'results/tables'; F=ROOT/'results/figures'
s=pd.read_csv(T/'summary.csv'); p=pd.read_csv(T/'paired_bootstrap.csv'); c=pd.read_csv(T/'ann_controls.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
bits=[32,16,8,4,1]; x=np.arange(5); models=s.model.unique(); colors=['#0072B2','#D55E00','#009E73']
def finish(fig,name):
    fig.tight_layout()
    for ext in ['pdf','png','svg']: fig.savefig(F/f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9,3.6),sharey=True)
for ax,arm in zip(axs,['exact','ann0']):
    for m,col in zip(models,colors):
        a=p[(p.model==m)&(p.arm==arm)&(p.metric=='instability5')&(p.cluster=='query')].set_index('bits').loc[bits[1:]]
        y=np.r_[0,a.delta]; lo=np.r_[0,a.lo]; hi=np.r_[0,a.hi]
        ax.errorbar(x,y,yerr=[y-lo,hi-y],marker='o',label=m,color=col,capsize=3)
    ax.set(xticks=x,xticklabels=bits,xlabel='Representation bits',title={'exact':'Exhaustive search','ann0':'IVF-Flat (rebuild 0)'}[arm]); ax.grid(alpha=.2)
axs[0].set_ylabel('Top-5 instability vs FP32'); axs[1].legend(frameon=False,fontsize=8); finish(fig,'ranking_stability')
fig,axs=plt.subplots(2,2,figsize=(9,6))
for ax,metric,label in zip(axs.flat,['hit5','mrr10','score_rmse','doc_rmse'],['Context hit@5','MRR@10','Score RMSE','Document vector RMSE']):
    for m,col in zip(models,colors):
        a=s[(s.model==m)&(s.arm=='exact')].set_index('bits').loc[bits]
        ax.plot(x,a[metric],marker='o',color=col,label=m)
    ax.set(xticks=x,xticklabels=bits,xlabel='Representation bits',ylabel=label); ax.grid(alpha=.2)
axs[0,0].legend(frameon=False,fontsize=8); finish(fig,'quality_distortion')
fig,axs=plt.subplots(1,2,figsize=(9,3.6))
for m,col in zip(models,colors):
    for arm,style in [('exact','-'),('ann0','--')]:
        a=s[(s.model==m)&(s.arm==arm)].set_index('bits').loc[bits]
        axs[0].plot(x,a.latency_ms,style,marker='o',color=col,label=f'{m} {arm}')
    a=s[(s.model==m)&(s.arm=='ann0')].set_index('bits').loc[bits]
    axs[1].plot(x,a.doc_code_bytes/2**20,marker='o',color=col,label=m)
    axs[1].plot(x,a.index_bytes/2**20,':',color=col)
for ax in axs: ax.set(xticks=x,xticklabels=bits,xlabel='Representation bits'); ax.grid(alpha=.2)
axs[0].set_ylabel('Batch-amortized ms/query'); axs[1].set_ylabel('MiB (packed solid; ANN index dotted)'); axs[0].legend(fontsize=7,frameon=False); finish(fig,'resources')
fig,axs=plt.subplots(1,3,figsize=(11,3.5),sharey=True)
for ax,m in zip(axs,models):
    for arm,comp,style,label in [('ann0','same_precision_exact','-','ANN vs exact'),('ann1','same_precision_rebuild0','--','Rebuild vs rebuild')]:
        a=c[(c.model==m)&(c.arm==arm)&(c.comparison==comp)&(c.metric=='instability5')].set_index('bits').loc[bits]
        ax.errorbar(x,a['mean'],yerr=[a['mean']-a.lo,a.hi-a['mean']],fmt=style+'o',capsize=3,label=label)
    ax.set(xticks=x,xticklabels=bits,xlabel='Representation bits',title=m); ax.grid(alpha=.2)
axs[0].set_ylabel('Top-5 instability'); axs[-1].legend(fontsize=8,frameon=False); finish(fig,'ann_rebuild_controls')
fig,axs=plt.subplots(1,2,figsize=(9,4),sharey=True)
for ax,arm in zip(axs,['exact','ann0']):
    for idx,(m,col) in enumerate(zip(models,colors)):
        a=p[(p.model==m)&(p.arm==arm)&(p.metric=='hit5')&(p.cluster=='query')].set_index('bits').loc[bits[1:]]
        y=a.delta*100; lo=a.lo*100; hi=a.hi*100
        ax.errorbar(np.arange(4)+(idx-1)*.12,y,yerr=[y-lo,hi-y],fmt='o',color=col,capsize=3,label=m)
    ax.axhline(0,color='#777777',lw=1,ls='--');ax.grid(alpha=.2)
    ax.set(xticks=np.arange(4),xticklabels=bits[1:],xlabel='Representation bits',title={'exact':'Exhaustive search','ann0':'IVF-Flat (rebuild 0)'}[arm])
axs[0].set_ylabel('Paired context hit@5 change (percentage points)')
axs[1].legend(frameon=False,fontsize=8);finish(fig,'paired_context_hit5')
