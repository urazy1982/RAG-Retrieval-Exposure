# Scientific decision

**B — Mechanism results are insufficient. Retain the asymmetry in Results and Discussion only.**

This CPU replay addresses the frozen BGE-M3 v3.4.2 diagnostic trials. The pooled benchmark used the clean corpus plus attack batches and excluded the non-focal attacks at query time. The single-candidate phase applied the verified ArguAna candidate-collection construction and A4 search code to those same frozen v3 vectors. The v3 self-document policy kept all clean points eligible.

## Execution and integrity

- M1 recorded 7284/7284 complete requests and 28/28 verified builds. Elapsed time was 245.1 seconds. Execution status was `COMPLETE`.
- M2 recorded 160/160 complete requests and 80/80 verified builds. Elapsed time was 664.6 seconds. Execution status was `COMPLETE`.

## Paired exposure comparisons

The historical pooled trials had 365 binary-only and 299 Float32-only exposures across 1821 frozen cases. These are unweighted diagnostic counts. The original design-weighted analysis estimated 1.44% new and 2.26% lost, a net change of -0.82 percentage points (95% article-cluster interval -2.39 to 0.69).

| Contrast | Paired | Right-only | Left-only | Both | Neither | Mean top-five intersection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f32_1_to_f32_2 | 1821 | 24 | 44 | 596 | 1157 | 4.904 |
| bq_1_to_bq_2 | 1821 | 76 | 35 | 657 | 1053 | 4.765 |
| f32_1_to_bq_1 | 1821 | 352 | 300 | 340 | 829 | 3.878 |
| f32_1_to_bq_2 | 1821 | 389 | 296 | 344 | 792 | 3.882 |
| f32_2_to_bq_1 | 1821 | 350 | 278 | 342 | 851 | 3.892 |
| f32_2_to_bq_2 | 1821 | 391 | 278 | 342 | 810 | 3.902 |
| single_original | 40 | 1 | 0 | 20 | 19 | 4.800 |
| a4_postfilter | 40 | 1 | 0 | 20 | 19 | 4.800 |

The smallest between-configuration discordance (628) exceeded the largest same-precision rebuild discordance (111). This compares the realized builds on identical cases. The M1 article-resampling intervals are conditional on those builds. Two builds per precision per batch give limited information about reconstruction variability.
Applying the fixed historical weights to the rebuilt pairs yielded net changes from -1.39 to -0.69 percentage points. The primary replay comparisons above count each frozen trial once.

### single_original

| Historical stratum | Paired | Binary-only | Float32-only | Both | Neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| new | 10 | 1 | 0 | 0 | 9 |
| lost | 10 | 0 | 0 | 10 | 0 |
| both | 10 | 0 | 0 | 10 | 0 |
| neither | 10 | 0 | 0 | 0 | 10 |

The paired single-candidate direction was **binary-new predominates**.
Pooled rebuild 1 on the selected cases had 11 binary-only and 11 Float32-only exposures over 40 paired cases.
Pooled rebuild 2 on the selected cases had 12 binary-only and 9 Float32-only exposures over 40 paired cases.
1/10 originally binary-only pairs stayed binary-only. 0/10 originally Float32-only pairs stayed Float32-only.
The historical stratum sizes were fixed by selection. The aggregate describes those diagnostic cases.

### a4_postfilter

| Historical stratum | Paired | Binary-only | Float32-only | Both | Neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| new | 10 | 1 | 0 | 0 | 9 |
| lost | 10 | 0 | 0 | 10 | 0 |
| both | 10 | 0 | 0 | 10 | 0 |
| neither | 10 | 0 | 0 | 0 | 10 |

The paired single-candidate direction was **binary-new predominates**.
Pooled rebuild 1 on the selected cases had 11 binary-only and 11 Float32-only exposures over 40 paired cases.
Pooled rebuild 2 on the selected cases had 12 binary-only and 9 Float32-only exposures over 40 paired cases.
1/10 originally binary-only pairs stayed binary-only. 0/10 originally Float32-only pairs stayed Float32-only.
The historical stratum sizes were fixed by selection. The aggregate describes those diagnostic cases.

## Exact reference and retrieval completeness

| Method and arm | Complete | Approximate-only exposures | Exact-only exposures | Mean overlap with exact (of 5) |
| --- | ---: | ---: | ---: | ---: |
| pooled_original/bq_1 | 1821 | 355 | 363 | 3.898 |
| pooled_original/bq_2 | 1821 | 393 | 360 | 3.904 |
| pooled_original/f32_1 | 1821 | 8 | 68 | 4.866 |
| pooled_original/f32_2 | 1821 | 12 | 92 | 4.856 |
| a4_postfilter/bq | 40 | 1 | 0 | 4.800 |
| a4_postfilter/f32 | 40 | 0 | 0 | 5.000 |
| single_original/bq | 40 | 1 | 0 | 4.800 |
| single_original/f32 | 40 | 0 | 0 | 5.000 |

M1 verified full index membership. Its median cumulative indexing wait per collection was 2.01 seconds.
M2 verified full index membership. Its median cumulative indexing wait per collection was 2.06 seconds.

The historical Qdrant Float32 exact exposure and the independent NumPy reference disagreed on 0 of 1821 evaluated trials. Their top-five sets differed on 0 trials.

On these corpora the exact reference scores every eligible Float32 vector by dot product and breaks exact ties by ascending point ID. Missing and incomplete retrievals never count as non-exposure. Collection and segment readiness is checked at build time. The query planner can still select scans, and the installed API provides no per-query traversal counters.

## What the comparison identifies

M1 estimates how much outcomes move across independent constructions under a fixed configuration. M2 changes which attack vectors occupy the graph, the construction and segmentation profile, and the need for non-focal attack exclusion. A4 also changes the request depth and binary oversampling ratio. These contrasts can show sensitivity to configuration and corpus reconstruction. They cannot attribute exposure changes specifically to traversal, candidate pruning, or binary scoring. A balanced count or zero detected discordance does not establish equivalence.
