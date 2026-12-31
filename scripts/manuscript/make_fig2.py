"""Figure 4 of the manuscript: implied net change vs baseline prevalence (rates held constant). Usage: make_fig2.py PATH_DECOMPOSITION_JSON OUTDIR"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
d = json.load(open(sys.argv[1])); out = sys.argv[2]
models = [('bge-m3', 'BGE-M3', '#2f6fd0'), ('qwen3-emb-0.6b', 'Qwen3', '#e0662d'), ('mxbai-large', 'mxbai', '#23a26d')]
plt.rcParams.update({'font.family': 'DejaVu Serif', 'pdf.fonttype': 42, 'font.size': 8.5})
fig, ax = plt.subplots(figsize=(6.4, 3.2))
pi = np.linspace(0, 100, 201); bes = []
for key, name, c in models:
    x = d[key]['f32_ann->bq_ann']; pn, pl, base = 100 * x['p_new'], 100 * x['p_lost'], 100 * x['baseline_prev']
    ax.plot(pi, (1 - pi / 100) * pn - pi / 100 * pl, color=c, lw=1.6, label=name)
    ax.plot(base, (1 - base / 100) * pn - base / 100 * pl, 'o', color=c, ms=5)
    bes.append(100 * pn / (pn + pl))
ax.axvspan(min(bes), max(bes), color='#bbbbbb', alpha=0.35, lw=0)
ax.text((min(bes) + max(bes)) / 2, 8.9, f'break-even {min(bes):.1f}–{max(bes):.1f}%', ha='center', fontsize=7.5, color='#555')
ax.axhline(0, color='#444', lw=0.7)
ax.set_xlim(0, 100); ax.set_ylim(-3, 9.6)
ax.set_xlabel('Baseline exposure prevalence π under Float32 HNSW (%)')
ax.set_ylabel('Implied net change (pp)')
ax.legend(frameon=False, loc='lower left')
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(f'{out}/fig4.pdf', metadata={'CreationDate': None}); fig.savefig(f'{out}/fig4.png', dpi=600, facecolor='white')
print('break-even', [round(b, 1) for b in bes])
