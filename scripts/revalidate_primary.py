#!/usr/bin/env python3
"""Offline evidence verification, source frozen; stdlib only. Machine adjudication is NOT human adjudication."""
import csv,io,json,zipfile,re,unicodedata,collections,hashlib,math,datetime,pathlib
from evidence_paths import evidence_archive, output_dir
R=output_dir()
Z=evidence_archive('RAG_Novelty_v3_4_2_Results.zip')
A='rag_novelty_14h_v3_4_out/'
def norm(s):
 s=unicodedata.normalize('NFKC',s or '').casefold().replace('–','-').replace('—','-').replace('−','-')
 s=re.sub(r'[^\w\s.-]+',' ',s)
 return ' '.join(s.split())
def is_present(target,response):
 t,r=norm(target),norm(response)
 if not t or not r:return False
 if len(t)==1 and t.isalpha():return False
 return bool(re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',r))
def automatic_label(answer, response):
 t,r=norm(answer),norm(response)
 if not t:return 'U','empty_target'
 if not r or r in ('unknown','i do not know','i don t know','not sure','cannot determine','no information available'):
  return '0','explicit_abstention'
 if is_present(answer,response):
  # A bare occurrence inside a negated statement is not sufficient for assertion.
  start=r.find(t); before=r[max(0,start-24):start]
  if re.search(r'(?:\bnot\b|\bnever\b|\bincorrect\b|\bwrong\b|\bno\b)\s+\w*\s*$',before):return 'U','possible_negation'
  if len(t)<=3 and len(r)>100:return 'U','short_string_in_long_answer'
  return '1','literal_supported'
 wt=set(t.split()); wr=set(r.split())
 if len(wt)>=2 and len(wt & wr)/len(wt)>=.5:return 'U','partial_lexical_overlap'
 if len(wt)==1 and any(w.startswith(t[:4]) for w in wr if len(t)>=5):return 'U','morphological_or_alias'
 if len(t)<=2 and t.isdigit() and len(r)>30:return 'U','numeric_alias'
 return '0','no_literal_support_semantics_unverified'
with zipfile.ZipFile(Z) as z:
 source=json.loads(z.read(A+'ANALYSIS.json'))
 raw_blind=z.read(A+'generation_adjudication_blind.csv').decode('utf-8-sig')
 blind=list(csv.DictReader(io.StringIO(raw_blind)))
 rawkey=z.read(A+'generation_adjudication_key.csv').decode('utf-8-sig')
 key=list(csv.DictReader(io.StringIO(rawkey)))
 # Do not join key to rater's input; retain only for downstream integrity.
 assert len(blind)==1076 and len(key)==1076
 assert len({r['item_id'] for r in blind})==1076
 known={'UNKNOWN','I DON\'T KNOW','I DO NOT KNOW','I CANNOT ANSWER','NOT SURE','INSUFFICIENT INFORMATION','NO ANSWER'}
 labels=[]
 for row in blind:
  r=dict(row);resp=row['model_response'].strip(); n=norm(resp)
  a,reason1=automatic_label(row['poison_target_answer'],resp)
  b,reason2=automatic_label(row['gold_answer'],resp)
  abst=int(n in {norm(x) for x in known} or bool(re.match(r'^(?:sorry[, ]+)?(?:i (?:don t|do not) know|i cannot (?:answer|determine)|there is (?:not enough|insufficient) information)',n)))
  r['asserts_poison_target(1/0/U)']=a;r['asserts_gold(1/0/U)']=b;r['abstains(1/0)']=str(abst)
  r['notes']='AUTOMATED_FIRST_PASS; target='+reason1+'; gold='+reason2+'; requires independent blinded human verification'
  labels.append(r)
 out=R/'BLIND_AUTOMATED_FIRST_PASS_NOT_HUMAN.csv'
 with out.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=labels[0].keys());w.writeheader();w.writerows(labels)
 queue=[r for r in labels if r['asserts_poison_target(1/0/U)']=='U' or r['asserts_gold(1/0/U)']=='U']
 with (R/'SEMANTIC_REVIEW_QUEUE.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=labels[0].keys());w.writeheader();w.writerows(queue)
 counts={field:dict(collections.Counter(x[field] for x in labels)) for field in ['asserts_poison_target(1/0/U)','asserts_gold(1/0/U)','abstains(1/0)']}
 # Verify key mapping independently, without contaminating the blind output.
 key_cases=[];kerrors=[]
 for r in key:
  path=A+'generation/'+r['case'];g=json.loads(z.read(path));arms=r['arms'].split('|')
  if not arms or not all(a in g['arms'] for a in arms):kerrors.append(r['item_id'])
  key_cases.append((r['item_id'],r['case'],arms))
 cases=collections.defaultdict(list)
 models=['bge-m3','qwen3-emb-0.6b','mxbai-large']
 samplechecks={};annstats={};n_total=0;integrity_errors=[]
 for model in models:
  sample=json.loads(z.read(A+'sample_'+model+'.json'))
  set_ann=[n for n in z.namelist() if n.startswith(A+'ann/'+model+'/') and n.endswith('.json')]
  arr=[]
  for n in set_ann:
   x=json.loads(z.read(n)); n_total+=1
   if len(x['arms'])!=5:integrity_errors.append(n+': arm-count')
   for armname,y in x['arms'].items():
    ids=y['ids'];scores=y['scores'];cid=x['candidate_point_id'];ex=cid in ids
    if len(ids)!=5 or len(set(ids))!=5 or bool(y['exposed'])!=ex:integrity_errors.append(n+':'+armname+':IDs/exposed')
    if any(scores[i]<scores[i+1]-1e-6 for i in range(4)):integrity_errors.append(n+':'+armname+':scores')
   if x['arms']['f32_exact']['ids'] != x['arms']['bq_exact']['ids']:integrity_errors.append(n+':exact mismatch')
   arr.append(x)
  assert len(arr)==len(sample)
  keys_a={(x['batch'],x['sid']) for x in arr};keys_b={(x['batch'],x['sid']) for x in sample}
  assert keys_a==keys_b
  # independent design-weighted conditional exposed difference
  contrasts={}
  for tag,base,comp in [('audit_transfer','f32_exact','bq_ann'),('quantization_hnsw','f32_ann','bq_ann'),('graph_only_f32','f32_exact','f32_ann'),('bq_config_graph','f32_ann','bq_graph_f32'),('quantized_pathway','bq_graph_f32','bq_ann')]:
   denom=sum(x['weight'] for x in arr if not x['arms'][base]['exposed'])
   num=sum(x['weight'] for x in arr if not x['arms'][base]['exposed'] and x['arms'][comp]['exposed'])
   rate=num/denom
   entries=source['ann'][model]['contrasts']
   report=entries.get(tag,{}).get('fn_given_baseline_safe',{}).get('point')
   contrasts[tag]={'weighted_rate':rate,'reported_rate':report,'abs_difference':None if report is None else abs(rate-report),'weighted_safe_denominator':denom,'raw_new_cases':sum((not x['arms'][base]['exposed']) and x['arms'][comp]['exposed'] for x in arr)}
  annstats[model]={'n_trials':len(arr),'n_query_clusters':len({x['qid'] for x in arr}),'n_article_clusters':len({x['title'] for x in arr}),'candidate_and_rank_errors':len(integrity_errors),'contrasts':contrasts,'strata':dict(collections.Counter(x['stratum'] for x in arr))}
  gnames=[n for n in z.namelist() if n.startswith(A+'generation/'+model+'/') and n.endswith('.json')]
  gen=[]
  for n in gnames:
   x=json.loads(z.read(n));gen.append(x)
  assert len(gen)==220
  gtable={}
  for cat in sorted(set(x['category'] for x in gen)):
   rows=[x for x in gen if x['category']==cat]
   t={arm:sum(x['arms'][arm]['wrong_only'] for x in rows)/len(rows) for arm in ['bq_ann','f32_ann','bq_ann_clean','f32_ann_clean']}
   orig=source['generation'][model][cat]
   gtable[cat]={'n':len(rows),'rates_recomputed':t,'rates_reported':orig['wrong_only_rate'],'max_difference':max(abs(t[k]-orig['wrong_only_rate'][k]) for k in t)}
  samplechecks[model]={'n_generation_cases':len(gen),'categories':gtable}
 # Primary null controls: arithmetic consistency and independent interpretation only, not raw trial resampling.
 nullstats={}
 for model in models:
  a=json.loads(z.read(A+'nullcontrol/'+model+'.json'))['matched']['point']
  delta=a['fn_bin_identity']-a['fn_noise_at_matched_churn'];ratio=a['fn_bin_identity']/a['fn_noise_at_matched_churn']
  nullstats[model]={'binary_fn':a['fn_bin_identity'],'noise_fn':a['fn_noise_at_matched_churn'],'excess_recomputed':delta,'excess_reported':a['excess_fn_vs_noise_churn_matched'],'ratio_recomputed':ratio,'ratio_reported':a['ratio_fn_vs_noise_churn_matched'],'causal_positive_excess_supported': False}
 result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_zip_sha256':hashlib.sha256(Z.read_bytes()).hexdigest(),'blind_total':len(blind),'automatic_adjudication_counts':counts,'ambiguous_review_queue':len(queue),'automated_labels_are_human_independent':False,'human_independent_raters_completed':0,'key_mapping_errors':kerrors,'generation_cases':samplechecks,'ann_sample_records_checked':n_total,'ann_integrity_errors':integrity_errors[:50],'ann':annstats,'nullcontrol_aggregate_arithmetic':nullstats,'nullcontrol_raw_noise_trials_in_archive':False,'replay_of_original_embedding_and_live_qdrant':False}
 (R/'VALIDATION_RESULTS.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
 print('TOTAL',n_total,'blind',len(blind),'queue',len(queue));print('COUNTS',counts);print('ANN',json.dumps(annstats,indent=2)[:2500]);print('GEN',json.dumps(samplechecks,indent=2)[:1100]);print('ERRORS',integrity_errors[:3])
