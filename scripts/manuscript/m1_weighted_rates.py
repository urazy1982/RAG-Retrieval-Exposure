"""Reproduce the weighted columns of Table 6 (BGE-M3 rebuild diagnostics).
Usage: python3 m1_weighted_rates.py mechanism/M1_PAIRED_TRIALS.csv <v3.4.2 out>/sample_bge-m3.json
Applies the original v3.4.2 design weights to each fixed rebuild pair; no interval is computed."""
import csv, json, sys
from collections import Counter
pairs, sample = sys.argv[1:3]
w = {str(r['sid']): r['weight'] for r in json.load(open(sample))}
acc = {}
for r in csv.DictReader(open(pairs)):
    acc.setdefault(r['contrast'], Counter())[r['outcome']] += w[r['sid']]
for c, C in acc.items():
    T = sum(C.values()); safe = C['neither'] + C['new']; exp = C['both'] + C['lost']
    print(f"{c:16s} p_new {100*C['new']/safe:5.2f}  p_lost {100*C['lost']/exp:5.2f}  "
          f"turnover {100*(C['new']+C['lost'])/T:4.2f}  net {100*(C['new']-C['lost'])/T:+.2f}  pi {100*exp/T:.1f}")
