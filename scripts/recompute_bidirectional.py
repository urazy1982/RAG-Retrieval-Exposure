#!/usr/bin/env python3
"""Recompute BOTH directions, unconditional net, conditional new-exposure, and article-cluster CIs from raw ANN rows."""
import csv, json, zipfile, collections
from pathlib import Path
import numpy as np
from evidence_paths import evidence_archive,output_dir

Z=evidence_archive('RAG_Novelty_v3_4_2_Results.zip')
PRE='rag_novelty_14h_v3_4_out/'
models=['bge-m3','qwen3-emb-0.6b','mxbai-large']
records=[]; summary={}; B=3000
with zipfile.ZipFile(Z) as z:
    for mi,model in enumerate(models):
        names=[n for n in z.namelist() if n.startswith(PRE+'ann/'+model+'/') and n.endswith('.json')]
        arr=[json.loads(z.read(n)) for n in names]
        assert len(arr)>1000
        labels=sorted({r['title'] for r in arr}); clusters={name:i for i,name in enumerate(labels)}
        weights=np.zeros(len(labels)); arm_sum={a:np.zeros(len(labels)) for a in ['f32_exact','f32_ann','bq_ann']}
        new=np.zeros(len(labels));lost=np.zeros(len(labels));new_ann=np.zeros(len(labels));lost_ann=np.zeros(len(labels));safe=np.zeros(len(labels));safe_new=np.zeros(len(labels))
        for r in arr:
            i=clusters[r['title']];w=float(r['weight']);weights[i]+=w
            e={a:bool(r['arms'][a]['exposed']) for a in arm_sum}
            for a in arm_sum:arm_sum[a][i]+=w*e[a]
            if not e['f32_exact']:safe[i]+=w;safe_new[i]+=w*e['bq_ann']
            new[i]+=w*(not e['f32_exact'] and e['bq_ann']); lost[i]+=w*(e['f32_exact'] and not e['bq_ann'])
            new_ann[i]+=w*(not e['f32_ann'] and e['bq_ann']);lost_ann[i]+=w*(e['f32_ann'] and not e['bq_ann'])
        def point(x,d=weights):return float(x.sum()/d.sum())
        rng=np.random.default_rng(20261124+mi)
        counts=rng.multinomial(len(labels),[1/len(labels)]*len(labels),size=B)
        den=counts@weights
        def ci(x,d=None):
            v=(counts@x)/(counts@d if d is not None else den)
            return [float(v) for v in np.quantile(v,[.025,.975])]
        results={
            'n_trials':len(arr),'n_article_clusters':len(labels),'bootstrap_replicates':B,
            'f32_exact_exposure':point(arm_sum['f32_exact']),
            'f32_ann_exposure':point(arm_sum['f32_ann']),
            'bq_ann_exposure':point(arm_sum['bq_ann']),
            'exact_to_binary':{
                'new_unconditional':point(new),'lost_unconditional':point(lost),
                'net':point(new-lost),'net_ci95':ci(new-lost),
                'conditional_new_given_exact_safe':point(safe_new,safe),
                'conditional_new_ci95':ci(safe_new,safe),
            },
            'f32ann_to_binary':{
                'new_unconditional':point(new_ann),'lost_unconditional':point(lost_ann),
                'net':point(new_ann-lost_ann),'net_ci95':ci(new_ann-lost_ann)
            }
        }
        assert abs(results['exact_to_binary']['net']-(results['bq_ann_exposure']-results['f32_exact_exposure']))<1e-12
        assert abs(results['f32ann_to_binary']['net']-(results['bq_ann_exposure']-results['f32_ann_exposure']))<1e-12
        summary[model]=results
        records.append({'model':model,'n_trials':len(arr),'exact_exposure_percent':100*results['f32_exact_exposure'],'binary_exposure_percent':100*results['bq_ann_exposure'],'new_pp':100*point(new),'lost_pp':100*point(lost),'net_pp':100*point(new-lost),'net_ci95_lo_pp':100*results['exact_to_binary']['net_ci95'][0],'net_ci95_hi_pp':100*results['exact_to_binary']['net_ci95'][1], 'f32ann_vs_binary_net_pp':100*point(new_ann-lost_ann),'f32ann_vs_binary_ci95_lo_pp':100*results['f32ann_to_binary']['net_ci95'][0],'f32ann_vs_binary_ci95_hi_pp':100*results['f32ann_to_binary']['net_ci95'][1], 'conditional_new_percent':100*results['exact_to_binary']['conditional_new_given_exact_safe']})
out=output_dir();(out/'BIDIRECTIONAL_RECOMPUTATION.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'BIDIRECTIONAL_RECOMPUTATION.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
for r in records:print(r)
