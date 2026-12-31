# Configuration-Dependent Poisoning Exposure in Quantized RAG

**Muhammet Ünal**<sup>†</sup> and **Uraz Yavanoğlu**<sup>*</sup>

Department of Computer Engineering, Faculty of Engineering, Gazi University, 06560 Ankara, Türkiye

**ORCID** · M.Ü. [0000-0002-2652-3278](https://orcid.org/0000-0002-2652-3278) · U.Y. [0000-0001-8358-8150](https://orcid.org/0000-0001-8358-8150)

<sup>†</sup> Principal author.  
<sup>*</sup> Correspondence: [uraz@gazi.edu.tr](mailto:uraz@gazi.edu.tr)

**Manuscript status** · Prepared for submission to *Applied Sciences* (MDPI).

## Abstract

Poisoning audits of retrieval-augmented generation (RAG) systems usually test one configuration, often exact search, while deployed systems use approximate, compressed vector indexes. We tested whether document-exposure audit outcomes transfer across retrieval paths. On an 18,891-passage Stanford Question Answering Dataset (SQuAD) corpus with fixed poisoned passages and three embedding models, we compared exact Float32 search, Float32 hierarchical navigable small world (HNSW) search and binary-quantized HNSW in Qdrant across 6329 stratified, design-weighted trials. Of trials safe under exact search, 2.2–3.8% became exposed under binary HNSW, and exposure differed in 2.8–3.1% of all weighted trials. Aggregate exposure fell by 1.4–2.2 percentage points; per-trial rates in the two directions showed no statistically detectable difference, and intervals are conditional on the realized index builds. In BGE-M3 diagnostics, same-precision rebuilds disagreed on 68 and 111 of 1821 trials, against 628–685 for Float32–binary pairings. In a NumPy reference implementation of exact binary retrieval, churn-matched Gaussian controls showed no positive compression-specific excess. In exploratory, outcome-selected cases labeled by artificial intelligence (AI) judges, poison-target assertions appeared only when the poisoned passage was in context. Audit outcomes are therefore configuration-dependent: audits should target the deployed configuration, and the results do not show that binary quantization intrinsically increases adversarial exposure.

**Keywords:** retrieval-augmented generation; corpus poisoning; binary quantization; approximate nearest neighbor search; HNSW; vector databases; security auditing; negative controls

## Start here

Run these commands from the extracted repository root with Python 3.11 or later. The checks use the standard library and need no network, GPU or private files.

```bash
python3 verify.py
python3 scripts/check_m1_m2.py
```

- [Study results](docs/RESULTS.md) explains the weighted comparisons and the limits of the answer analysis.
- [Counting answers](docs/ITEM_COUNTS.md) explains why 1,076 items contain 601 different strings.
- [Table and figure guide](docs/MANUSCRIPT_MAP.md) connects the article to the data and scripts.
- [Reproduction guide](docs/REPRODUCE.md) distinguishes public integrity checks from analyses that require additional inputs.
