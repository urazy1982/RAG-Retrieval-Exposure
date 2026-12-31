# Reproduction guide

Run `python3 verify.py` on a fresh extraction. It checks the released files, the item histogram, the primary contrasts, sampling strata, exploratory bounds and the M1/M2 paired outcomes. For Git checkouts, the included attributes keep line endings stable. Run analyses in a separate copy because some scripts overwrite archived results.

The scripts generate 600 dpi PNGs and vector PDFs. Figures 1, 3 and 4 were regenerated with Matplotlib 3.10.8 and NumPy 2.3.5 using DejaVu Serif. Rendering may vary across versions. Run these commands from the repository root to regenerate all six figures in a separate directory.

```bash
mkdir -p plots
python3 scripts/manuscript/make_fig1.py results/recomputed/PATH_DECOMPOSITION.json plots
python3 scripts/manuscript/make_fig2.py results/recomputed/PATH_DECOMPOSITION.json plots
python3 scripts/manuscript/make_figs_extra.py results/recomputed/PATH_DECOMPOSITION.json precision_extension/results/tables plots
```

The source folders contain selected experimental code for reading. Original machine paths in run manifests identify historical inputs. The public integrity and archived-output checks run without private trial archives or a live database. Primary trial-level recomputation and final adjudication require archived inputs available from the corresponding author on request, and a full replay requires the original environments, data and model weights.

For the private archive scripts, set `RAG_EVIDENCE_VAULT` to the directory containing `archives/`. The optional reweighting script also requires `RAG_SENSITIVITY_ARCHIVE` set to the original sensitivity ZIP filename in that directory. Keep private inputs and any regenerated worksheets outside public repositories. See [supplementary inputs](../precision_extension/INPUTS_NOT_INCLUDED.md) for the clean precision study.

RELEASE_SHA256.json covers the payload. SHA256SUMS covers the payload and RELEASE_SHA256.json. Historical input digests describe the original experiment.
