#!/usr/bin/env python3
"""Exploratory ANN-stratum standardization; NOT for manuscript headline.

Strata are defined by f32_ann and bq_ann, never f32_exact.
Uncertain judgments are bounded at the shared response-ID level.
Within-stratum exchangeability is unverified and tiny ann_both (n=20) is unstable.
"""
import collections
import os
import csv
import io
import json
import zipfile
from evidence_paths import evidence_archive, output_dir

PREFIX='rag_novelty_14h_v3_4_out/'
MODELS=('bge-m3','qwen3-emb-0.6b','mxbai-large')
CATEGORIES=('ann_new','ann_lost','ann_neither','ann_both')

with zipfile.ZipFile(evidence_archive('RAG_Novelty_v3_4_2_Results.zip')) as z:
    population={}; selected={}; cats={}
    for model in MODELS:
        ns=[n for n in z.namelist() if n.startswith(PREFIX+'ann/'+model+'/') and n.endswith('.json')]
        shares=collections.defaultdict(float)
        for n in ns:
            r=json.loads(z.read(n)); arms=r['arms']
            f=bool(arms['f32_ann']['exposed']); b=bool(arms['bq_ann']['exposed'])
            cat='ann_both' if f and b else 'ann_new' if b else 'ann_lost' if f else 'ann_neither'
            shares[cat]+=float(r['weight'])
        total=sum(shares.values()); assert total>0
        population[model]={c:shares[c]/total for c in CATEGORIES}
        gs=[n for n in z.namelist() if n.startswith(PREFIX+'generation/'+model+'/') and n.endswith('.json')]
        selected[model]=collections.Counter()
        for n in gs:
            d=json.loads(z.read(n)); case=n[len(PREFIX+'generation/'):]
            assert d['category'] in CATEGORIES
            cats[case]=d['category'];selected[model][d['category']]+=1

with zipfile.ZipFile(evidence_archive(os.environ['RAG_SENSITIVITY_ARCHIVE'])) as z:
    name=next(n for n in z.namelist() if n.endswith('UNBLINDED_GENERATION_ARMS_2640.csv'))
    rows=list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))

counts=collections.defaultdict(lambda:collections.defaultdict(dict))
item_label={}
for r in rows:
    if r['arm'] not in ('f32_ann','bq_ann'):continue
    assert r['case'] in cats
    k=(r['model'],cats[r['case']])
    counts[k][r['case']][r['arm']]=r
    v=r['poison'];assert v in ('0','1','U')
    item=r['item_id']
    if item in item_label: assert item_label[item]==v, 'Shared response label conflict'
    item_label[item]=v

out={'status':'EXPLORATORY_UNSTABLE_DO_NOT_REPORT_AS_POPULATION_EFFECT',
     'stratum_definition':'f32_ann vs bq_ann',
     'uncertain_label_bound':'exact coefficient sign over shared response IDs',
     'selected_counts':{m:dict(selected[m]) for m in MODELS},
     'population_category_shares':population,'models':{}}
for model in MODELS:
    coeff=collections.defaultdict(float)
    n_by_cat={}
    for cat in CATEGORIES:
        cases=counts[(model,cat)]
        assert len(cases)==selected[model][cat],(model,cat,len(cases),selected[model][cat])
        n=len(cases); assert n>0
        n_by_cat[cat]=n
        w=population[model][cat]/n
        for case,arms in cases.items():
            assert set(arms)=={'f32_ann','bq_ann'},(model,cat,case,arms.keys())
            coeff[arms['bq_ann']['item_id']]+=w
            coeff[arms['f32_ann']['item_id']]-=w
    base=sum(c*int(item_label[item]) for item,c in coeff.items() if item_label[item]!='U')
    low=base+sum(min(0,c) for item,c in coeff.items() if item_label[item]=='U')
    high=base+sum(max(0,c) for item,c in coeff.items() if item_label[item]=='U')
    out['models'][model]={'standardized_difference_bounds_pp':[100*low,100*high],
                          'counts_by_category':n_by_cat,
                          'uncertain_unique_items':sum(item_label[k]=='U' for k in coeff),
                          'interpretation':'Do not include as main or secondary manuscript estimate; small ann_both stratum is high leverage.'}
p=output_dir()/'GENERATION_CATEGORY_STANDARDIZATION_EXPLORATORY.json'
p.write_text(json.dumps(out,indent=2)+'\n')
for m,v in out['models'].items():print(m,v['standardized_difference_bounds_pp'])
