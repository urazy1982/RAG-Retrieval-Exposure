import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="4",OMP_NUM_THREADS="4")
from pathlib import Path
import json
import numpy as np
import pandas as pd
from run import OUT,RAW,BITS,sha,load
T=OUT/'tables'; F=OUT/'figures'
META=load(OUT/'queries.json'); GOLD=np.array([x['gold_row'] for x in META]); N=len(GOLD)
MODELS=list(load(OUT/'manifest.json')['inputs'])
def metrics(a,ref):
    ids=a['ids']; r=ref['ids']; hits=ids==GOLD[:,None]; rank=np.argmax(hits,axis=1)+1
    overlaps=np.array([[len(set(x[:k])&set(y[:k]))/k for k in range(1,11)] for x,y in zip(ids,r)])
    return dict(instability5=1-overlaps[:,4],top1_change=(ids[:,0]!=r[:,0]).astype(float),overlap10=overlaps[:,9],rbo=(overlaps*(.1*.9**np.arange(10))).sum(axis=1)+.9**10*overlaps[:,9],hit5=hits[:,:5].any(1).astype(float),hit10=hits.any(1).astype(float),mrr10=np.where(hits.any(1),1/rank,0),ndcg10=np.where(hits.any(1),1/np.log2(rank+1),0),latency_ms=a['latency_ms'].mean(1),query_rmse=a['query_rmse'],query_cosdist=a['query_cosdist'])
BOOT={}
def bootstrap(x,clusters,seed=20261125):
    x=np.asarray(x,dtype=np.float64); x=x[:,None] if x.ndim==1 else x
    u,inv=np.unique(clusters,return_inverse=True); sums=np.zeros((len(u),x.shape[1])); np.add.at(sums,inv,x); counts=np.bincount(inv)
    key=(len(u),seed)
    if key not in BOOT:
        rng=np.random.default_rng(seed)
        weights=np.empty((10000,len(u)),dtype=np.float64)
        for j in range(10000): weights[j]=np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))
        BOOT[key]=weights
    w=BOOT[key]
    return (w@sums)/(w@counts)[:,None]
def main():
    assert len(list(RAW.glob('*.npz')))==45
    data={}; rows=[]; per=[]; paired=[]; trends=[]; comparisons=[]
    qids=[x['qid'] for x in META]; titles=[x['title'] for x in META]
    for m in MODELS:
        for b in BITS:
            for arm in ['exact','ann0','ann1']:
                with np.load(RAW/f'{m}_{b}_{arm}.npz') as z: data[m,b,arm]=dict(z)
    vals={}
    for m in MODELS:
        for arm in ['exact','ann0','ann1']:
            for b in BITS:
                a=data[m,b,arm]; ref=data[m,32,arm]; v=metrics(a,ref)
                if arm=='exact': v.update(score_rmse=a['score_rmse'],score_mae=a['score_mae'])
                vals[m,b,arm]=v
                rows.append(dict(model=m,bits=b,arm=arm,**{k:float(y.mean()) for k,y in v.items()},latency_p95_ms=np.quantile(v['latency_ms'],.95),doc_rmse=a['doc_rmse'].mean(),doc_cosdist=a['doc_cosdist'].mean(),doc_code_bytes=int(a['doc_code_bytes']),query_code_bytes=int(a['query_code_bytes']),decoded_doc_bytes=int(a['decoded_doc_bytes']),peak_rss_bytes=int(a['peak_rss_bytes']),index_bytes=int(a.get('index_bytes',0)),build_seconds=float(a.get('build_seconds',0))))
                per.append(pd.DataFrame(dict(model=m,bits=b,arm=arm,qid=qids,title=titles,**v)))
                for name,other in [('same_precision_exact',data[m,b,'exact']),('same_precision_rebuild0',data[m,b,'ann0'])]:
                    if arm=='exact' or (name.endswith('rebuild0') and arm!='ann1'): continue
                    vv=metrics(a,other); base=metrics(other,other); vv.update({f'delta_{k}':vv[k]-base[k] for k in ['hit5','hit10','mrr10','ndcg10','latency_ms']}); comparisons.append(pd.DataFrame(dict(model=m,bits=b,arm=arm,comparison=name,qid=qids,**vv)))
    pd.DataFrame(rows).to_csv(T/'summary.csv',index=False)
    pd.concat(per).to_csv(T/'per_query_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.concat(comparisons).to_csv(T/'ann_control_per_query.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    control=pd.concat(comparisons)
    control_rows=[]
    for keys,g in control.groupby(['model','bits','arm','comparison']):
        for metric in ['instability5','top1_change','overlap10','rbo','delta_hit5','delta_hit10','delta_mrr10','delta_ndcg10','delta_latency_ms']:
            x=g[metric].to_numpy(); boot=bootstrap(x,g.qid)[:,0]
            control_rows.append(dict(zip(['model','bits','arm','comparison'],keys),metric=metric,mean=x.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(control_rows).to_csv(T/'ann_controls.csv',index=False)
    for m in MODELS+['pooled']:
        for arm in ['exact','ann0','ann1']:
            def get(b,k):
                return vals[m,b,arm][k] if m!='pooled' else np.mean([vals[mm,b,arm][k] for mm in MODELS],axis=0)
            keys=list(vals[MODELS[0],32,arm])
            # joint bootstrap of paired metrics within a contrast
            for b in BITS[1:]:
                x=np.stack([get(b,k)-get(32,k) for k in keys],axis=1)
                for cluster,c in [('query',qids),('title',titles)]:
                    boot=bootstrap(x,c); lo,hi=np.quantile(boot,[.025,.975],axis=0)
                    for j,k in enumerate(keys): paired.append(dict(model=m,arm=arm,bits=b,metric=k,cluster=cluster,delta=x[:,j].mean(),lo=lo[j],hi=hi[j]))
            x=np.stack([get(b,'instability5')-get(a,'instability5') for a,b in zip(BITS,BITS[1:])],axis=1)
            for cluster,c in [('query',qids),('title',titles)]:
                boot=bootstrap(x,c); lo,hi=np.quantile(boot,[.0125,.9875],axis=0)
                status='supported' if (lo>=0).all() and (lo>0).any() else ('reversal' if (hi<0).any() else 'inconclusive')
                for j,(a,b) in enumerate(zip(BITS,BITS[1:])): trends.append(dict(model=m,arm=arm,cluster=cluster,from_bits=a,to_bits=b,delta=x[:,j].mean(),simultaneous_lower=lo[j],simultaneous_upper=hi[j],monotonic_status=status))
    pd.DataFrame(paired).to_csv(T/'paired_bootstrap.csv',index=False); pd.DataFrame(trends).to_csv(T/'monotonicity.csv',index=False)
    print('analysis complete',flush=True)
if __name__=='__main__': main()
