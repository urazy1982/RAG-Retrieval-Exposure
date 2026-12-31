#!/usr/bin/env python3
"""Independent article-cluster paired bootstrap of primary RAG ANN contrasts."""
import json,zipfile,pathlib,collections,csv
import numpy as np
from evidence_paths import evidence_archive, output_dir
ROOT=output_dir()
p=evidence_archive('RAG_Novelty_v3_4_2_Results.zip');z=zipfile.ZipFile(p);pre='rag_novelty_14h_v3_4_out/'
src=json.loads(z.read(pre+'ANALYSIS.json'))
models=['bge-m3','qwen3-emb-0.6b','mxbai-large']
contrast=[('audit_transfer','f32_exact','bq_ann'),('quantization_hnsw','f32_ann','bq_ann'),('graph_only_f32','f32_exact','f32_ann'),('bq_config_graph','f32_ann','bq_graph_f32'),('quantized_pathway','bq_graph_f32','bq_ann')]
all_rows=[];out={}
for mi,model in enumerate(models):
 fs=[x for x in z.namelist() if x.startswith(pre+'ann/'+model+'/') and x.endswith('.json')]
 records=[json.loads(z.read(x)) for x in fs]
 titles=sorted(set(x['title'] for x in records));idx={s:i for i,s in enumerate(titles)}
 rng=np.random.default_rng(20261117+mi)
 bootstrap_counts=rng.multinomial(len(titles),[1/len(titles)]*len(titles),size=2000)
 out[model]={}
 for name,base,comp in contrast:
  numer=np.zeros(len(titles));denom=np.zeros(len(titles))
  for x in records:
   ti=idx[x['title']];w=float(x['weight'])
   if not x['arms'][base]['exposed']:
    denom[ti]+=w
    if x['arms'][comp]['exposed']:numer[ti]+=w
  bp_num=bootstrap_counts@numer; bp_den=bootstrap_counts@denom
  samples=np.divide(bp_num,bp_den,out=np.full_like(bp_num,np.nan),where=bp_den>0)
  samples=samples[np.isfinite(samples)]
  pt=numer.sum()/denom.sum();ci=[float(x) for x in np.quantile(samples,[.025,.975])]
  orig=src['ann'][model]['contrasts'].get(name,{}).get('fn_given_baseline_safe')
  origci=orig['ci95'] if orig else None
  r={'n_articles':len(titles),'n_trials':len(records),'bootstrap_replicates':len(samples),'point':float(pt),'ci95_fresh_seed':ci,'original_ci95':origci,'original_point':orig['point'] if orig else None,'point_absolute_difference':abs(pt-orig['point']) if orig else None}
  out[model][name]=r
  all_rows.append({'model':model,'contrast':name,'point':pt,'ci_lo':ci[0],'ci_hi':ci[1],'original_ci_lo':origci[0] if origci else '','original_ci_hi':origci[1] if origci else '','original_point':orig['point'] if orig else '','n_clusters':len(titles),'n_trials':len(records)})
(ROOT/'BOOTSTRAP_INDEPENDENT.json').write_text(json.dumps(out,indent=2)+'\n')
with (ROOT/'BOOTSTRAP_INDEPENDENT.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=all_rows[0]);w.writeheader();w.writerows(all_rows)
for model in models:
 print(model,'audit=',out[model]['audit_transfer']['point'],out[model]['audit_transfer']['ci95_fresh_seed'],'q_hnsw=',out[model]['quantization_hnsw']['point'],out[model]['quantization_hnsw']['ci95_fresh_seed'])
