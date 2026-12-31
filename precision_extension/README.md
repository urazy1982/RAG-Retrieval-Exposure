# Ubuntu-RAG — supplementary CPU precision extension

This package is independent of the frozen v3.4.2 primary study and the M1/M2 evidence. Start with [results/REPORT.md](results/REPORT.md) for findings, [PROTOCOL.md](PROTOCOL.md) for the pre-execution locked analysis plan, and [REPRODUCE.md](REPRODUCE.md) for reproducibility and archive verification.

- 3 models × 5 precision representations × 3 search/rebuild arms = 45 arm checkpoints.
- 2,400 unique queries and 18,891 corpus passages per model.
- Exhaustive and approximate results are separate. The lower-bit representations are simulated with reconstructed FP32 scoring, not native low-bit index execution.
- CPU-only; no encoder loading or embedding regeneration.


Publication artifacts: results/tables (CSV, LaTeX, Markdown), results/figures (PDF, SVG, PNG). Original measurements are results/raw; independent replication is results/replication_raw. Clean cached input matrices are included in results/inputs. All source files and evidence are covered by SHA256SUMS.txt.

No historical results are overwritten. Use a separate destination for new independent runs.
