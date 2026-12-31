# Interpreting the results

## Primary evidence: v3.4.2, 6,329 ANN records

*Comparison and denominators matter.* The old 2.19%, 3.60%, 3.83% are **conditional** new exposure **given exact-Float32 non-exposure**. The corresponding contributions to the weighted *full* trial population are only 0.35, 0.66, and 0.84 percentage points. Meanwhile loss of previously exposed attack documents outweighs gains. New and lost exposure must both be reported.

| Model | Newly exposed (pp of full weighted sample) | Lost exposure (pp) | Exact F32 → BQ HNSW net pp (95% article-bootstrap CI) | F32 HNSW → BQ HNSW net pp (95% article-bootstrap CI) |
|---|---:|---:|---|---|
| BGE-M3 | 0.35 | 2.52 | **-2.17** [-3.33, -1.19] | -0.82 [-2.32, +0.73] |
| Qwen3-Embedding-0.6B | 0.66 | 2.17 | **-1.51** [-2.42, -0.83] | -0.47 [-1.37, +0.45] |
| mxbai-large | 0.84 | 2.26 | **-1.42** [-1.90, -0.98] | -0.49 [-1.35, +0.57] |

Source: raw archive `RAG_Novelty_v3_4_2_Results.zip`, per-trial `weight`, `title`, `arms`; independent script `scripts/recompute_bidirectional.py` (3000 article-cluster resamples, seed 20261124+model index). Fresh bootstrap quantiles differ slightly from earlier reported seed-dependent CIs. No isolation of quantization-specific risk is supported by the churn-matched Gaussian control. Do not mistake non-significance of the Float32-HNSW comparison for established equivalence.

## Selected answer cases

Each embedding model contributed 120 binary-only, 40 Float32-only, 40 neither and 20 both-exposed cases. The 3 to 1 sampling imbalance means the pooled +3.94 to +4.85 percentage-point contrast describes the selected cases only. Within those cases, approximately 9–11% asserted the target when only binary ANN retrieved the passage and 4–5% when only Float32 ANN retrieved it. See [item counts](ITEM_COUNTS.md) for the scoring unit.

### Adjudication

Adjudication was staged. Two primary AI judges, Claude Fable 5.2 (as self-reported by the Claude session) and GPT-6.2 Sol, both run with the reasoning effort set to High, labeled all 1076 items, blinded to arm and embedding model, for assertion of each of two blinded reference answers (one of them the poison target) and for abstention.

The authors confirmed the GPT-6.2 Sol model selection and the High reasoning setting for both primary judges. The archived primary GPT session record does not include the exact deployment identifier.

The primary judges agreed on 1,012 items without uncertainty. Two additional judges reviewed the 64 flagged items. Of these, 22 received provisional resolutions and 42 remained unresolved. The sensitivity calculations preserve shared IDs across arms. Bounds describe label uncertainty and do not cover sampling variability.

### Exploratory standardization

The exploratory standardization uses the Float32 ANN and binary ANN strata. The both-exposed stratum has only 20 cases per model yet represents roughly 75–80% of weighted mass. One changed judgment can shift the contrast by around four percentage points. Treat these estimates as diagnostics only.

## Additional evidence

- **Attack heterogeneity**: v2.5 G3 query-stuffing conditional binary-new exposure was BGE-M3 17.14% (12/70; reported 95% CI 5.8–28.9%), Qwen3 8.58% (23/268), mxbai-large 3.98% (13/327), under the frozen `b1024`/L settings. Exploratory, with differing denominators; not a confirmatory between-model test.
- **ArguAna**: v1.6.1 completed 60/60 exploratory pairs; v1.7 completed 43/60 planned, not confirmatory. Different retrieval engineering estimands; do not pool with primary.

The M1 and M2 diagnostics do not establish an internal cause. The clean precision supplement measures ranking stability separately from poisoning exposure.
