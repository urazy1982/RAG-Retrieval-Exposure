# Manuscript-to-repository map

Article: *Configuration-Dependent Poisoning Exposure in Quantized RAG* (M. Ünal, U. Yavanoğlu; prepared for submission to *Applied Sciences*).

"Vault" means the separately distributed private evidence vault (`RAG_EVIDENCE_VAULT`, see `REPRODUCE.md`). `V342_OUT` is the directory `rag_novelty_14h_v3_4_out/` extracted from the vault archive `RAG_Novelty_v3_4_2_Results.zip`.

## Main text

| Manuscript item | Script | Output in this repository | Needs vault |
|---|---|---|---|
| Table 1 (retrieval configurations) | none; settings are in `source/primary/src/ragv3/qdrant_run.py` (`HNSW`, `SEGMENTS`) and `mechanism/M1_FREEZE.json` | — | no |
| Table 2 (exact Float32 → binary HNSW: rates, turnover, net change) | `scripts/manuscript/path_decomposition.py V342_OUT OUT.json`; cross-check `scripts/recompute_bidirectional.py`; turnover = new share + lost share | `results/recomputed/PATH_DECOMPOSITION.json` (`f32_exact->bq_ann`), `results/recomputed/BIDIRECTIONAL_RECOMPUTATION.csv` | yes |
| Table 3, Figure 3 (retrieval-path decomposition) | `scripts/manuscript/path_decomposition.py V342_OUT OUT.json`, then `scripts/manuscript/make_fig1.py OUT.json DIR` (writes fig3.pdf and fig3.png directly) | `results/recomputed/PATH_DECOMPOSITION.json`, `figures/fig3.*` | decomposition yes; figure no |
| Section 3.6 numbers (Proposition 1 bounds, step-level and end-to-end turnover) | arithmetic on `results/recomputed/PATH_DECOMPOSITION.json` | — | no |
| Conditional new-exposure bootstrap | `scripts/bootstrap_primary.py` | `results/BOOTSTRAP_INDEPENDENT.csv` | yes |
| Figure 1 (study flow) | `scripts/manuscript/make_figs_extra.py results/recomputed/PATH_DECOMPOSITION.json precision_extension/results/tables DIR` | `figures/fig1.*` | no |
| Figure 2 (bidirectional transitions) | same command | `figures/fig2.*` | no |
| Figure 4 (break-even sensitivity, Proposition 2) | `scripts/manuscript/make_fig2.py results/recomputed/PATH_DECOMPOSITION.json DIR` (writes fig4.pdf and fig4.png directly) | `figures/fig4.*` | no |
| Table 4 (NumPy exact binary retrieval, matched quality, churn-matched Gaussian controls) | `scripts/validate_v25.py` for recall, gap and new exposure; control intervals, churn and rotations from `V342_OUT/nullcontrol/*.json` (`matched.point`, `matched.ci95`) | `results/PRIMARY_VALIDATION_RESULTS.json`, `results/recomputed/V25_CONFIRMATION_CHECK.json` | yes |
| Section 4.2 clean-query overlap (0.991 … 0.817) | gates in `V342_OUT/ANALYSIS.json` (`clean_overlap_with_exact_f32_top5`) | — | yes |
| Section 4.5 query-stuffing genre | `scripts/validate_v25.py` (`g3_query_stuffing_fn_rate`) | `results/recomputed/V25_CONFIRMATION_CHECK.json` | yes |
| Table 5 (retrieval-to-answer transfer; outcome-selected, secondary analysis) | `scripts/revalidate_primary.py`; bounds from `UNBLINDED_GENERATION_ARMS_2640.csv` in the vault sensitivity archive | `results/RECONCILIATION_SUMMARY.json`, `results/SENSITIVITY_SUMMARY.json` | yes |
| Table 6, Figure 5 (BGE-M3 rebuild diagnostics, M1) | `scripts/check_m1_m2.py`; weighted columns `scripts/manuscript/m1_weighted_rates.py mechanism/M1_PAIRED_TRIALS.csv V342_OUT/sample_bge-m3.json`; figure `scripts/manuscript/make_figs_extra.py` reads the counts and weighted net changes directly from `mechanism/M1_STATISTICS.json` | `mechanism/M1_PAIRED_TRIALS.csv`, `mechanism/M1_STATISTICS.json`, `results/recomputed/M1_WEIGHTED_RATES.txt`, `figures/fig5.*` | figure and counts no; recomputing Table 6 weights yes |
| Section 4.6 single-candidate diagnostic (M2) | `scripts/check_m1_m2.py` | `mechanism/M2_PAIRED_TRIALS.csv`, `mechanism/M2_STATISTICS.json`, `results/recomputed/M1_M2_INDEPENDENT_ROW_CHECK.json` | no |
| Appendix A, Tables A1–A2 | `scripts/manuscript/appendix_diagnostics.py V342_OUT OUT.json` | `results/recomputed/APPENDIX_A_DIAGNOSTICS.json` | yes |
| Appendix B, Tables B1–B2, Figure B1 (clean-retrieval precision gradient; no attack passages) | `precision_extension/` (locked `PROTOCOL.md`, `run.py`, `analyze.py`); figure `scripts/manuscript/make_figs_extra.py` | `precision_extension/results/tables/paired_bootstrap.csv`, `summary.csv`, `ann_controls.csv`, `monotonicity.csv`, `results/REPORT.md`, `figures/figB1.*` | cached inputs only (not in Git; see `precision_extension/INPUTS_NOT_INCLUDED.md`) |
| Section 6 test-suite statement | `PYTHONPATH=src python3 -m pytest -q tests` in `source/primary` (simulated Qdrant server) | — | no |

## Supplementary Materials

| Supplementary item | Source |
|---|---|
| Section S1 (frozen protocol and decision rules) | `source/primary/src/ragv3/qdrant_run.py`, `common.py`, `generate.py`; `mechanism/M1_FREEZE.json`, `mechanism/M2_FREEZE.json` |
| Table S1 (unweighted transition counts) | `scripts/manuscript/raw_transition_counts.py V342_OUT OUT.csv` → `results/recomputed/RAW_TRANSITION_COUNTS.csv` |
| Table S2 (discordant trials by batch) | `mechanism/M1_STATISTICS.json` (`by_batch`) |
| Table S3 (exposure per rebuilt index) | `mechanism/M1_STATISTICS.json` (`arms`) |
| Table S4 (single-candidate outcomes) | `mechanism/M2_PAIRED_TRIALS.csv` |
| Table S5 (reproducibility map) | this file |

Scope notes:

- The churn-matched Gaussian controls and relevance-based Recall@5 belong to the v2.5 NumPy exact-search analysis only. HNSW clean top-5 overlap is not Recall@5.
- M1/M2 are BGE-M3 diagnostics, not randomized causal identification; M2 is outcome-selected. Neither identifies an internal HNSW mechanism.
- `results/PAIRED_SENSITIVITY_BOUNDS.csv` contains the pooled binary-minus-Float32 answer difference that was withdrawn as a population comparison; it is kept for traceability only.
- The precision extension uses FAISS IVF-Flat and simulated reduced-precision scoring without rescoring; it measures clean ranking stability only, not poisoning exposure.
- The ArguAna results are exploratory and incomplete and are not pooled with the primary contrasts.
