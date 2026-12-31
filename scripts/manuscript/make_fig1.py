"""Figure 3 of the manuscript: waterfall of net exposure change by retrieval-path step. Usage: make_fig1.py PATH_DECOMPOSITION_JSON OUTDIR"""
import json, sys, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = json.load(open(sys.argv[1])); out = sys.argv[2]
models = [('bge-m3', 'BGE-M3'), ('qwen3-emb-0.6b', 'Qwen3-Embedding-0.6B'), ('mxbai-large', 'mxbai-embed-large-v1')]
steps = [('f32_exact->f32_ann', 'Graph\ntraversal'), ('f32_ann->bq_graph_f32', 'Binary\ncollection'),
         ('bq_graph_f32->bq_ann', 'Binary\nscoring')]
GOOD, BAD, NET = '#5aa469', '#d9534f', '#9a9a9a'
plt.rcParams.update({'font.family': 'DejaVu Serif', 'pdf.fonttype': 42, 'font.size': 8.5})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, (key, name) in zip(axes, models):
    s = 0.0
    for j, (st, lab) in enumerate(steps):
        v = 100 * d[key][st]['net']
        ax.bar(j, v, bottom=s, color=GOOD if v > 0 else BAD, alpha=0.7, width=0.62, edgecolor='none')
        ax.plot([j + 0.31, j + 0.69], [s + v, s + v], color='#777', lw=0.6, ls=':')
        ytxt = (s + v - 0.08) if v < 0 else (s + v + 0.08)
        ax.text(j, ytxt, f"{v:+.2f}".replace('-', '−'), ha='center', va='top' if v < 0 else 'bottom', fontsize=7.5)
        s += v
    tot = 100 * d[key]['f32_exact->bq_ann']['net']
    assert abs(tot - s) < 0.01, (key, tot, s)
    ax.bar(3, tot, color=NET, width=0.62, edgecolor='none')
    ax.text(3, tot - 0.08, f"{tot:+.2f}".replace('-', '−'), ha='center', va='top', fontsize=7.5, fontweight='bold')
    ax.axhline(0, color='#444', lw=0.7)
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in steps] + ['Net\nchange'], fontsize=6.6)
    ax.set_title(name, fontsize=8.5, fontweight='bold')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.set_ylim(-2.75, 0.55)
axes[0].set_ylabel('Change in weighted exposure (pp)')
fig.tight_layout(w_pad=1.0)
os.makedirs(out, exist_ok=True)
fig.savefig(f'{out}/fig3.pdf', metadata={'CreationDate': None}); fig.savefig(f'{out}/fig3.png', dpi=600)
print('ok')
