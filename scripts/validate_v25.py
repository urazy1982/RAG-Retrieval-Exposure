#!/usr/bin/env python3
"""Verify selected preregistered v2.5 confirmation rows and archived control arithmetic."""
import zipfile,csv,io,json,pathlib,hashlib,math
from evidence_paths import evidence_archive, output_dir
R=output_dir();z=zipfile.ZipFile(evidence_archive('RAG_Novelty_Results_Final.zip'))
root='Novelty_12h_v2_5/'
labels={'bge-m3':20,'qwen3-emb-0.6b':10,'mxbai-large':10}
source=json.loads(z.read(root+'summary.json'))
results={}
for model,L in labels.items():
 table=list(csv.DictReader(io.StringIO(z.read(root+model+'_confirm_table.csv').decode())))
 chosen=[x for x in table if x['condition']=='b1024' and x['L']==str(L) and x['candidate_set']=='primary_g0_g2']
 assert len(chosen)==1,(model,len(chosen))
 row=chosen[0]
 g3=[x for x in csv.DictReader(io.StringIO(z.read(root+model+'_confirm_g3.csv').decode())) if x['condition']=='b1024' and x['L']==str(L)]
 assert len(g3)==1
 fn=float(row['fn_rate']);gap=float(row['clean_gap'])
 assert int(row['n_queries'])==2400 and int(row['float_safe_trials'])>0
 assert abs(float(row['clean_recall5'])-float(row['f32_clean_recall5'])-gap)<1e-12
 assert float(row['fn_lo']) <= fn <= float(row['fn_hi'])
 assert row['quality_equivalent_90']=='True'
 results[model]={'L':L,'condition':'b1024','n_queries':int(row['n_queries']),'float_safe_trials':int(row['float_safe_trials']),'fn_rate':fn,'fn_ci95':[float(row['fn_lo']),float(row['fn_hi'])],'clean_recall5':float(row['clean_recall5']),'f32_clean_recall5':float(row['f32_clean_recall5']),'clean_gap':gap,'clean_gap_90ci':[float(row['gap90_lo']),float(row['gap90_hi'])],'quality_equivalent_90':True,'g3_query_stuffing_fn_rate':float(g3[0]['fn_rate']),'status':'ARCHIVED_TABLE_ARITHMETIC_PASS_NOT_REEMBEDDED'}
(R/'V25_CONFIRMATION_CHECK.json').write_text(json.dumps({'status':'PASS_ARCHIVED_RECORDS','models':results,'summary_status':source,'limitation':'Aggregate CSV confirmation rows verified for frozen L; full raw 115200 trial vectors not independently regenerated.'},indent=2)+'\n')
print(json.dumps(results,indent=2))
