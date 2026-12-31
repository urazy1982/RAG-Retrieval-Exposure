# CPU-only supplementary embedding precision stability study

**Separate supplementary study; frozen v3.4.2 and M1/M2 remain unchanged.**

## Scope and methods

All 2,400 unique confirmation queries and 18,891 original clean passages were evaluated for BGE-M3, Qwen3-Embedding-0.6B, and mxbai-large. The known context passage is the only positive label; retrieval quality estimates are context recovery, not full relevance judgments. Original cached Float32 vectors were verified against frozen corpus hashes and query-shard manifests. No encoder was loaded or invoked. Both query and passage vectors were quantized; normalized reconstructed Float32 dot products used throughout. See the locked PROTOCOL.md for exact scaling, tie rules, hypotheses and statistical methods. FP32 is also renormalized; this is a supplementary operational baseline, not a rerun of the primary study.

Exhaustive search isolates representation distortion. CPU FAISS IVF-Flat tests the combination of precision and approximate candidate selection, with two independent same-precision rebuilds. No rescoring. All lower-bit results use simulated scoring; physical packed payload sizes are not compressed index resident sizes. Both implementations score in FP32. Exact uses four CPU threads, ANN uses one, so timing is not a matched-thread head-to-head benchmark. Batch timing includes search and ranking, not encoding or index construction; 3 repetitions at batch size 32, shared amortized latency per query. Timing is descriptive, uses fixed arm order, and may reflect shared-host system load; a read-only historical checksum scan overlapped part of the run. RSS is cumulative process high-water, not isolated per-arm memory.

## Exhaustive retrieval results

| model | bits | Instability [95% CI] | hit5 | mrr10 | overlap10 | latency_ms | Packed MiB | score_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bge-m3 | 32 | 0.0000 [0.0000, 0.0000] | 0.8792 | 0.7742 | 1.0000 | 1.1648 | 73.7930 | 0.0000 |
| bge-m3 | 16 | 0.0000 [0.0000, 0.0000] | 0.8792 | 0.7741 | 0.9998 | 1.1557 | 36.8965 | 1.367e-05 |
| bge-m3 | 8 | 0.0116 [0.0097, 0.0135] | 0.8779 | 0.7743 | 0.9893 | 1.1548 | 18.5203 | 0.0007 |
| bge-m3 | 4 | 0.1643 [0.1586, 0.1700] | 0.8733 | 0.7618 | 0.8360 | 1.1533 | 9.2962 | 0.0223 |
| bge-m3 | 1 | 0.3689 [0.3608, 0.3771] | 0.8137 | 0.6917 | 0.6181 | 0.7988 | 2.3060 | 0.1319 |
| mxbai-large | 32 | 0.0000 [0.0000, 0.0000] | 0.8471 | 0.7234 | 1.0000 | 1.1126 | 73.7930 | 0.0000 |
| mxbai-large | 16 | 0.0001 [0.0000, 0.0002] | 0.8475 | 0.7234 | 1.0000 | 1.1200 | 36.8965 | 1.255e-05 |
| mxbai-large | 8 | 0.0096 [0.0079, 0.0113] | 0.8479 | 0.7243 | 0.9911 | 1.1311 | 18.5203 | 0.0007 |
| mxbai-large | 4 | 0.1608 [0.1552, 0.1665] | 0.8404 | 0.7139 | 0.8472 | 1.1708 | 9.2962 | 0.0327 |
| mxbai-large | 1 | 0.3150 [0.3073, 0.3229] | 0.8004 | 0.6691 | 0.6867 | 0.8490 | 2.3060 | 0.1384 |
| qwen3-emb-0.6b | 32 | 0.0000 [0.0000, 0.0000] | 0.8550 | 0.7559 | 1.0000 | 1.1716 | 73.7930 | 0.0000 |
| qwen3-emb-0.6b | 16 | 0.0001 [0.0000, 0.0002] | 0.8550 | 0.7558 | 1.0000 | 1.1558 | 36.8965 | 9.559e-06 |
| qwen3-emb-0.6b | 8 | 0.0033 [0.0024, 0.0044] | 0.8550 | 0.7557 | 0.9952 | 1.1684 | 18.5203 | 0.0004 |
| qwen3-emb-0.6b | 4 | 0.0695 [0.0653, 0.0737] | 0.8579 | 0.7540 | 0.9305 | 1.1514 | 9.2962 | 0.0083 |
| qwen3-emb-0.6b | 1 | 0.3036 [0.2960, 0.3112] | 0.8221 | 0.7127 | 0.6912 | 0.8220 | 2.3060 | 0.0703 |

## Approximate retrieval (rebuild 0)

| model | bits | Instability [95% CI] | hit5 | mrr10 | overlap10 | latency_ms | Packed MiB | Index MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bge-m3 | 32 | 0.0000 [0.0000, 0.0000] | 0.8150 | 0.7191 | 1.0000 | 0.3979 | 73.7930 | 74.1877 |
| bge-m3 | 16 | 0.0125 [0.0104, 0.0147] | 0.8150 | 0.7195 | 0.9868 | 0.3907 | 36.8965 | 74.1877 |
| bge-m3 | 8 | 0.0310 [0.0275, 0.0347] | 0.8179 | 0.7235 | 0.9686 | 0.4054 | 18.5203 | 74.1877 |
| bge-m3 | 4 | 0.2004 [0.1938, 0.2072] | 0.8163 | 0.7142 | 0.8034 | 0.4102 | 9.2962 | 74.1877 |
| bge-m3 | 1 | 0.4012 [0.3925, 0.4100] | 0.7600 | 0.6448 | 0.5901 | 0.4466 | 2.3060 | 74.1877 |
| mxbai-large | 32 | 0.0000 [0.0000, 0.0000] | 0.8200 | 0.7009 | 1.0000 | 0.4038 | 73.7930 | 74.1877 |
| mxbai-large | 16 | 0.0030 [0.0020, 0.0041] | 0.8192 | 0.6998 | 0.9969 | 0.4213 | 36.8965 | 74.1877 |
| mxbai-large | 8 | 0.0142 [0.0121, 0.0163] | 0.8217 | 0.7022 | 0.9881 | 0.4428 | 18.5203 | 74.1877 |
| mxbai-large | 4 | 0.1704 [0.1645, 0.1762] | 0.8108 | 0.6889 | 0.8370 | 0.4702 | 9.2962 | 74.1877 |
| mxbai-large | 1 | 0.3278 [0.3198, 0.3363] | 0.7721 | 0.6448 | 0.6718 | 0.4470 | 2.3060 | 74.1877 |
| qwen3-emb-0.6b | 32 | 0.0000 [0.0000, 0.0000] | 0.8229 | 0.7303 | 1.0000 | 0.4232 | 73.7930 | 74.1877 |
| qwen3-emb-0.6b | 16 | 0.0057 [0.0042, 0.0073] | 0.8221 | 0.7299 | 0.9939 | 0.4456 | 36.8965 | 74.1877 |
| qwen3-emb-0.6b | 8 | 0.0182 [0.0157, 0.0207] | 0.8242 | 0.7318 | 0.9788 | 0.4348 | 18.5203 | 74.1877 |
| qwen3-emb-0.6b | 4 | 0.0950 [0.0898, 0.1002] | 0.8258 | 0.7278 | 0.9060 | 0.4252 | 9.2962 | 74.1877 |
| qwen3-emb-0.6b | 1 | 0.3268 [0.3186, 0.3351] | 0.7829 | 0.6810 | 0.6676 | 0.4391 | 2.3060 | 74.1877 |

## Interpretation of clean retrieval quality

Pooled exact-search context hit@5 changes, in percentage points, paired against FP32:

| bits | Change (pp) | 95% lower (pp) | 95% upper (pp) |
| --- | --- | --- | --- |
| 16 | 0.0139 | 0.0000 | 0.0417 |
| 8 | -0.0139 | -0.0833 | 0.0556 |
| 4 | -0.3194 | -0.6667 | 0.0278 |
| 1 | -4.8333 | -5.4722 | -4.2083 |

The binary representation has the largest context-recovery loss. The INT4 and INT8 intervals include zero in the pooled analysis: these quality effects are inconclusive, despite ranking instability. This is not an equivalence or noninferiority test. Model-specific estimates show both gains and losses; none are excluded.

FP32 same-precision index rebuild instability (top-5):

| model | mean | lo | hi |
| --- | --- | --- | --- |
| bge-m3 | 0.0936 | 0.0871 | 0.1003 |
| mxbai-large | 0.0417 | 0.0374 | 0.0462 |
| qwen3-emb-0.6b | 0.0624 | 0.0572 | 0.0677 |

Nonzero rebuild instability demonstrates that the approximate-index difference cannot be interpreted as quantization alone.

## Monotonicity (locked simultaneous criterion)

| model | arm | monotonic_status |
| --- | --- | --- |
| bge-m3 | exact | supported |
| bge-m3 | ann0 | supported |
| bge-m3 | ann1 | supported |
| mxbai-large | exact | supported |
| mxbai-large | ann0 | supported |
| mxbai-large | ann1 | supported |
| qwen3-emb-0.6b | exact | supported |
| qwen3-emb-0.6b | ann0 | supported |
| qwen3-emb-0.6b | ann1 | supported |
| pooled | exact | supported |
| pooled | ann0 | supported |
| pooled | ann1 | supported |

Title-cluster sensitivity (278 titles):

| model | arm | monotonic_status |
| --- | --- | --- |
| bge-m3 | exact | supported |
| bge-m3 | ann0 | supported |
| bge-m3 | ann1 | supported |
| mxbai-large | exact | supported |
| mxbai-large | ann0 | supported |
| mxbai-large | ann1 | supported |
| qwen3-emb-0.6b | exact | supported |
| qwen3-emb-0.6b | ann0 | supported |
| qwen3-emb-0.6b | ann1 | supported |
| pooled | exact | supported |
| pooled | ann0 | supported |
| pooled | ann1 | supported |

The criterion demands all four adjacent instability differences have nonnegative one-sided simultaneous lower bounds and at least one strictly positive bound. Reversal requires an adjacent upper bound below zero; remaining outcomes are inconclusive. This is a conditional claim for the evaluated quantizers and dataset, not a universal bit-width law. A small or zero FP32-to-FP16 effect can make the monotonic test inconclusive even if later drops increase instability. Negative and inconclusive estimates are retained in full. No hypotheses were revised after retrieval.

## Rebuild controls and uncertainty

See tables/ann_controls.csv for same-precision approximate-vs-exact and rebuild-vs-rebuild top-k stability and paired quality differences. Cross-precision ANN contrasts use the matching FP32 rebuild. Query-cluster bootstrap resamples identical query IDs across models and precisions; pooled models are averaged within query before resampling. Title-cluster sensitivity allows dependence among queries within article. Each contrast has 10,000 draws with fixed seed. Secondary intervals are descriptive; no equivalence claim is inferred from a confidence interval crossing zero.

## Reproducibility and preservation

45/45 arm checkpoints; 45 independent fixed-subset checks, all pass: True. Historical snapshot comparison: 20,894 files, 0 changes. Protocol hash and original input hashes verified. Cached clean corpus/query arrays are archived separately, enabling reruns without accessing frozen historical directories. See REPRODUCE.md for commands and checksum verification.

## Artifact inventory

- raw/*.npz: ranked row IDs, scores, all three latency repeats, per-document and per-query distortions, code and decoded byte counts, ANN index serialized size and build duration, cumulative RSS.
- tables: tidy summary, per-query data, paired bootstrap CIs, same-precision controls, monotonicity and formatted publication tables.
- figures: PDF, SVG and 300-dpi PNG.
- manifest.json: source paths, model identities, hashes, software and thread configuration; verification.json and historical_comparison.json: checks.
- inputs: clean Float32 matrices only, no modified passages or encoder weights.

## Full independent reproduction

All 45 arms were independently re-executed using only archived clean Float32 matrices, with 108,000 query-arm rankings and 1,080,000 ranked positions compared. Exact ranking agreement: True; maximum absolute score error: 0. Replication raw data are retained separately. Runtime and memory measurements are not expected to be identical.

## Additional descriptive working-memory audit

To avoid treating cumulative process high-water as per-arm memory, each model/precision and exact/ANN0 arm was measured in a new isolated process. Each audit loads the cached arrays, performs quantization, and searches the first 32 queries; ANN includes a complete index rebuild. RSS includes interpreter, mapped inputs, reference and reconstructed arrays and working memory; peak includes allocation transients. Current RSS is from /proc/self/statm and high-water RSS from getrusage; these distinct kernel counters may differ slightly. This descriptive audit was added without changing any hypothesis or primary outcome.

| model | bits | arm | baseline MiB | post-search RSS MiB | peak MiB |
| --- | --- | --- | --- | --- | --- |
| bge-m3 | 32 | exact | 45.5703 | 306.9531 | 306.5820 |
| bge-m3 | 32 | ann0 | 45.6094 | 423.9844 | 572.1914 |
| bge-m3 | 16 | exact | 45.5586 | 311.6562 | 396.8086 |
| bge-m3 | 16 | ann0 | 45.5742 | 426.6445 | 574.7266 |
| bge-m3 | 8 | exact | 45.5625 | 309.2695 | 378.4180 |
| bge-m3 | 8 | ann0 | 45.5430 | 423.4961 | 571.7031 |
| bge-m3 | 4 | exact | 45.5586 | 314.6328 | 425.1445 |
| bge-m3 | 4 | ann0 | 45.5352 | 421.4961 | 569.7305 |
| bge-m3 | 1 | exact | 45.5469 | 309.5625 | 380.4844 |
| bge-m3 | 1 | ann0 | 45.5430 | 422.2109 | 570.3789 |
| mxbai-large | 32 | exact | 45.5391 | 306.9219 | 306.5859 |
| mxbai-large | 32 | ann0 | 45.5781 | 421.2227 | 569.3672 |
| mxbai-large | 16 | exact | 45.5039 | 311.6016 | 396.7539 |
| mxbai-large | 16 | ann0 | 45.6406 | 419.8594 | 567.9570 |
| mxbai-large | 8 | exact | 45.5156 | 309.2188 | 378.3672 |
| mxbai-large | 8 | ann0 | 45.5820 | 433.3281 | 581.4414 |
| mxbai-large | 4 | exact | 45.5625 | 314.6328 | 425.1523 |
| mxbai-large | 4 | ann0 | 45.5391 | 434.5039 | 582.6641 |
| mxbai-large | 1 | exact | 45.5352 | 309.5547 | 380.4727 |
| mxbai-large | 1 | ann0 | 45.5312 | 421.8594 | 570.0039 |
| qwen3-emb-0.6b | 32 | exact | 45.5430 | 306.9180 | 306.5078 |
| qwen3-emb-0.6b | 32 | ann0 | 45.5781 | 418.5625 | 566.7695 |
| qwen3-emb-0.6b | 16 | exact | 45.5508 | 311.6523 | 396.8008 |
| qwen3-emb-0.6b | 16 | ann0 | 45.5742 | 413.9844 | 562.0820 |
| qwen3-emb-0.6b | 8 | exact | 45.5820 | 309.2891 | 378.4336 |
| qwen3-emb-0.6b | 8 | ann0 | 45.5195 | 417.4609 | 565.6680 |
| qwen3-emb-0.6b | 4 | exact | 45.6406 | 314.7461 | 425.3242 |
| qwen3-emb-0.6b | 4 | ann0 | 45.5781 | 424.8633 | 573.0312 |
| qwen3-emb-0.6b | 1 | exact | 45.5703 | 309.5859 | 380.5039 |
| qwen3-emb-0.6b | 1 | ann0 | 45.5820 | 419.2148 | 567.4062 |

The packed code payload is not the live decoded search memory, and the ANN index retains FP32 vectors for every representation. No native low-bit storage or latency claim is made.
