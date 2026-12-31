"""Unweighted transition counts by retrieval-path contrast (Supplementary Table S1).
Usage: raw_transition_counts.py V342_OUT_DIR OUT_CSV"""
import csv, glob, json, sys
OUT, dest = sys.argv[1:3]
STEPS = [('f32_exact', 'f32_ann'), ('f32_ann', 'bq_graph_f32'), ('bq_graph_f32', 'bq_ann'),
         ('f32_ann', 'bq_ann'), ('f32_exact', 'bq_ann')]
rows = []
for m in ['bge-m3', 'qwen3-emb-0.6b', 'mxbai-large']:
    rs = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/ann/{m}/*.json'))]
    for a, b in STEPS:
        new = sum((not r['arms'][a]['exposed']) and r['arms'][b]['exposed'] for r in rs)
        lost = sum(r['arms'][a]['exposed'] and (not r['arms'][b]['exposed']) for r in rs)
        rows.append(dict(model=m, contrast=f'{a}->{b}', n_trials=len(rs), newly_exposed=new, lost=lost, discordant=new + lost))
with open(dest, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'rows')
