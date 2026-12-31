"""Appendix A (Tables A1, A2): stratum sizes, design weights, Kish effective sample size,
raw exact-Float32 -> binary-HNSW transition counts and index builds per model.
Usage: python3 appendix_diagnostics.py <extracted rag_novelty_14h_v3_4_out> [OUT_JSON]"""
import json, glob, sys
from collections import Counter, defaultdict
out = sys.argv[1]; res = {}
for m in ['bge-m3', 'qwen3-emb-0.6b', 'mxbai-large']:
    rs = [json.load(open(f)) for f in glob.glob(f'{out}/ann/{m}/*.json')]
    n = Counter(r['stratum'] for r in rs); wt = defaultdict(set)
    for r in rs: wt[r['stratum']].add(r['weight'])
    w = [float(r['weight']) for r in rs]
    new = sum((not r['arms']['f32_exact']['exposed']) and r['arms']['bq_ann']['exposed'] for r in rs)
    lost = sum(r['arms']['f32_exact']['exposed'] and not r['arms']['bq_ann']['exposed'] for r in rs)
    builds = len({r['batch'] for r in rs})
    res[m] = dict(sampled=len(rs), strata={s: dict(sampled=n[s], weight=sorted(wt[s]), population=round(n[s] * min(wt[s])))
                                           for s in n},
                  weight_range=[min(w), max(w)], kish_ess=sum(w) ** 2 / sum(x * x for x in w),
                  raw_new=new, raw_lost=lost, index_builds=builds)
    print(f"{m:15s} n={len(rs)} weights {min(w):.1f}-{max(w):.1f} ESS {res[m]['kish_ess']:.0f} "
          f"raw new/lost {new}/{lost} builds {builds}  strata {dict(n)}")
if len(sys.argv) > 2: json.dump(res, open(sys.argv[2], 'w'), indent=1)
