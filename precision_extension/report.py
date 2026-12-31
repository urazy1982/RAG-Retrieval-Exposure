from pathlib import Path
import pandas as pd,json
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; T=OUT/'tables'
s=pd.read_csv(T/'summary.csv'); p=pd.read_csv(T/'paired_bootstrap.csv'); t=pd.read_csv(T/'monotonicity.csv'); c=pd.read_csv(T/'ann_controls.csv')
def table(frame):
    columns=list(frame.columns)
    def fmt(x): return (f'{x:.3e}' if 0<abs(x)<.00005 else f'{x:.4f}') if isinstance(x,float) else str(x)
    return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))
def pub(arm):
    a=s[s.arm==arm].copy()
    b=p[(p.arm==arm)&(p.cluster=='query')&(p.metric=='instability5')]
    a=a.merge(b[['model','bits','lo','hi']],on=['model','bits'],how='left').fillna({'lo':0,'hi':0})
    a['Instability [95% CI]']=[f'{x:.4f} [{l:.4f}, {h:.4f}]' for x,l,h in zip(a.instability5,a.lo,a.hi)]
    a['Packed MiB']=a.doc_code_bytes/2**20
    a['Index MiB']=a.index_bytes/2**20
    cols=['model','bits','Instability [95% CI]','hit5','mrr10','overlap10','latency_ms','Packed MiB']
    if arm=='exact': cols+=['score_rmse']
    else: cols+=['Index MiB']
    a=a[cols]
    a.to_csv(T/f'publication_{arm}.csv',index=False)
    (T/f'publication_{arm}.md').write_text(table(a)+'\n')
    (T/f'publication_{arm}.tex').write_text(a.to_latex(index=False,float_format='%.6g',escape=True))
    return a
exact=pub('exact'); ann=pub('ann0'); pub('ann1')
pooled=p[(p.model=='pooled')&(p.arm=='exact')&(p.cluster=='query')&(p.metric=='hit5')][['bits','delta','lo','hi']].copy()
pooled[['delta','lo','hi']]*=100
pooled=pooled.rename(columns={'delta':'Change (pp)','lo':'95% lower (pp)','hi':'95% upper (pp)'})
fp32_controls=c[(c.bits==32)&(c.comparison=='same_precision_rebuild0')&(c.metric=='instability5')][['model','mean','lo','hi']]
trend=t[t.cluster=='query'][['model','arm','monotonic_status']].drop_duplicates()
title=t[t.cluster=='title'][['model','arm','monotonic_status']].drop_duplicates()
verification=json.loads((OUT/'verification.json').read_text()); history=json.loads((OUT/'historical_comparison.json').read_text())
lines=['# CPU-only supplementary embedding precision stability study','',
'**Separate supplementary study; frozen v3.4.2 and M1/M2 remain unchanged.**','',
'## Scope and methods','',
'All 2,400 unique confirmation queries and 18,891 original clean passages were evaluated for BGE-M3, Qwen3-Embedding-0.6B, and mxbai-large. The known context passage is the only positive label; retrieval quality estimates are context recovery, not full relevance judgments. Original cached Float32 vectors were verified against frozen corpus hashes and query-shard manifests. No encoder was loaded or invoked. Both query and passage vectors were quantized; normalized reconstructed Float32 dot products used throughout. See the locked PROTOCOL.md for exact scaling, tie rules, hypotheses and statistical methods. FP32 is also renormalized; this is a supplementary operational baseline, not a rerun of the primary study.',
'',
'Exhaustive search isolates representation distortion. CPU FAISS IVF-Flat tests the combination of precision and approximate candidate selection, with two independent same-precision rebuilds. No rescoring. All lower-bit results use simulated scoring; physical packed payload sizes are not compressed index resident sizes. Both implementations score in FP32. Exact uses four CPU threads, ANN uses one, so timing is not a matched-thread head-to-head benchmark. Batch timing includes search and ranking, not encoding or index construction; 3 repetitions at batch size 32, shared amortized latency per query. Timing is descriptive, uses fixed arm order, and may reflect shared-host system load; a read-only historical checksum scan overlapped part of the run. RSS is cumulative process high-water, not isolated per-arm memory.',
'',
'## Exhaustive retrieval results','',table(exact),'','## Approximate retrieval (rebuild 0)','',table(ann),'',
'## Interpretation of clean retrieval quality','',
'Pooled exact-search context hit@5 changes, in percentage points, paired against FP32:','',table(pooled),'',
'The binary representation has the largest context-recovery loss. The INT4 and INT8 intervals include zero in the pooled analysis: these quality effects are inconclusive, despite ranking instability. This is not an equivalence or noninferiority test. Model-specific estimates show both gains and losses; none are excluded.','',
'FP32 same-precision index rebuild instability (top-5):','',table(fp32_controls),'',
'Nonzero rebuild instability demonstrates that the approximate-index difference cannot be interpreted as quantization alone.','',
'## Monotonicity (locked simultaneous criterion)','',table(trend),'',
'Title-cluster sensitivity (278 titles):','',table(title),'',
'The criterion demands all four adjacent instability differences have nonnegative one-sided simultaneous lower bounds and at least one strictly positive bound. Reversal requires an adjacent upper bound below zero; remaining outcomes are inconclusive. This is a conditional claim for the evaluated quantizers and dataset, not a universal bit-width law. A small or zero FP32-to-FP16 effect can make the monotonic test inconclusive even if later drops increase instability. Negative and inconclusive estimates are retained in full. No hypotheses were revised after retrieval.',
'',
'## Rebuild controls and uncertainty','',
'See tables/ann_controls.csv for same-precision approximate-vs-exact and rebuild-vs-rebuild top-k stability and paired quality differences. Cross-precision ANN contrasts use the matching FP32 rebuild. Query-cluster bootstrap resamples identical query IDs across models and precisions; pooled models are averaged within query before resampling. Title-cluster sensitivity allows dependence among queries within article. Each contrast has 10,000 draws with fixed seed. Secondary intervals are descriptive; no equivalence claim is inferred from a confidence interval crossing zero.',
'',
'## Reproducibility and preservation','',
f'45/45 arm checkpoints; {len(verification["checks"])} independent fixed-subset checks, all pass: {verification["all_pass"]}. Historical snapshot comparison: {history["files"]:,} files, {len(history["changed"])} changes. Protocol hash and original input hashes verified. Cached clean corpus/query arrays are archived separately, enabling reruns without accessing frozen historical directories. See REPRODUCE.md for commands and checksum verification.',
'',
'## Artifact inventory','',
'- raw/*.npz: ranked row IDs, scores, all three latency repeats, per-document and per-query distortions, code and decoded byte counts, ANN index serialized size and build duration, cumulative RSS.',
'- tables: tidy summary, per-query data, paired bootstrap CIs, same-precision controls, monotonicity and formatted publication tables.',
'- figures: PDF, SVG and 300-dpi PNG.',
'- manifest.json: source paths, model identities, hashes, software and thread configuration; verification.json and historical_comparison.json: checks.',
'- inputs: clean Float32 matrices only, no modified passages or encoder weights.','']
fullpath=OUT/'full_replication.json'
if fullpath.exists():
    full=json.loads(fullpath.read_text())
    lines.extend(['## Full independent reproduction','',f"All {full['arms']} arms were independently re-executed using only archived clean Float32 matrices, with {full['query_arm_observations']:,} query-arm rankings and {full['ranking_positions']:,} ranked positions compared. Exact ranking agreement: {full['all_pass']}; maximum absolute score error: {full['max_score_error']:.3g}. Replication raw data are retained separately. Runtime and memory measurements are not expected to be identical.",''])
mempath=T/'isolated_memory_audit.csv'
if mempath.exists():
    mem=pd.read_csv(mempath)
    mem['peak MiB']=mem.peak_rss_bytes/2**20
    mem['post-search RSS MiB']=mem.after_search_rss_bytes/2**20
    mem['baseline MiB']=mem.baseline_rss_bytes/2**20
    lines.extend(['## Additional descriptive working-memory audit','',
        'To avoid treating cumulative process high-water as per-arm memory, each model/precision and exact/ANN0 arm was measured in a new isolated process. Each audit loads the cached arrays, performs quantization, and searches the first 32 queries; ANN includes a complete index rebuild. RSS includes interpreter, mapped inputs, reference and reconstructed arrays and working memory; peak includes allocation transients. Current RSS is from /proc/self/statm and high-water RSS from getrusage; these distinct kernel counters may differ slightly. This descriptive audit was added without changing any hypothesis or primary outcome.','',
        table(mem[['model','bits','arm','baseline MiB','post-search RSS MiB','peak MiB']]),'',
        'The packed code payload is not the live decoded search memory, and the ANN index retains FP32 vectors for every representation. No native low-bit storage or latency claim is made.',''])
(OUT/'REPORT.md').write_text('\n'.join(lines))
