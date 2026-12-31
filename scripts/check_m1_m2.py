#!/usr/bin/env python3
"""Recompute the M1/M2 paired trial tallies from released CSVs (stdlib only)."""
from pathlib import Path
import csv, json
root=Path(__file__).resolve().parents[1]
summary={}
for phase in ('M1','M2'):
    stats={}
    with (root/'mechanism'/f'{phase}_PAIRED_TRIALS.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            key=row['contrast']; outcome=row['outcome']
            if outcome not in ('new','lost','both','neither'):
                raise ValueError(f'{phase} unexpected outcome {outcome}')
            if row['new'].lower()!=str(outcome=='new').lower() or row['lost'].lower()!=str(outcome=='lost').lower():
                raise ValueError(f'{phase} inconsistent outcome row')
            stat=stats.setdefault(key,dict(n=0,new=0,lost=0,both=0,neither=0))
            stat['n']+=1;stat[outcome]+=1
    summary[phase]=stats
assert summary['M1']['f32_1_to_f32_2']['new']+summary['M1']['f32_1_to_f32_2']['lost']==68
assert summary['M1']['bq_1_to_bq_2']['new']+summary['M1']['bq_1_to_bq_2']['lost']==111
assert sorted(summary['M1'][k]['new']+summary['M1'][k]['lost'] for k in ('f32_1_to_bq_1','f32_1_to_bq_2','f32_2_to_bq_1','f32_2_to_bq_2'))==[628,652,669,685]
assert summary['M2']['single_original']['n']==40 and summary['M2']['single_original']['new']==1 and summary['M2']['single_original']['lost']==0
assert summary['M2']['a4_postfilter']['n']==40 and summary['M2']['a4_postfilter']['new']==1 and summary['M2']['a4_postfilter']['lost']==0
print(json.dumps(summary,indent=2))
