"""Study flow chart (Fig 1), bidirectional transitions (Fig 2), rebuild diagnostics (Fig 5),
clean precision gradient (Fig B1). Usage: make_figs_extra.py PATH_DECOMPOSITION_JSON PRECISION_TABLES_DIR OUTDIR"""
import json, csv, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
pdj, ptab, out = sys.argv[1:4]
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8.5})
C = ['#2f6fd0', '#e0662d', '#23a26d']
def save(fig, name):
    with matplotlib.rc_context({'pdf.fonttype': 42} if name == 'fig1' else {}):
        fig.savefig(f'{out}/{name}.pdf', metadata={'CreationDate': None})
    fig.savefig(f'{out}/{name}.png', dpi=600, facecolor='white')
    plt.close(fig)

# ---------- Figure 1: study flow ----------
fig = plt.figure(figsize=(7.2, 6.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 92); ax.axis('off')
def box(x, y, w, h, title, body, fc='#f4f5f8', ec='#555b66'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h - 2.6, title, ha='center', va='top', fontsize=9, fontweight='bold')
    ax.text(x + w / 2, y + h - 7.0, body, ha='center', va='top', fontsize=7.5, linespacing=1.35)
def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='#444', lw=0.9, shrinkA=0, shrinkB=0))
box(14, 79, 72, 11, 'Corpus, queries and attacks',
    'SQuAD v1.1: 18,891 clean passages; 2400 frozen questions from 278 articles\n64-variant poisoned-passage bank; 48 primary candidates per question')
box(14, 63, 72, 11, 'Embedding (Float32, 1024 dimensions, L2-normalized)',
    'BGE-M3, Qwen3-Embedding-0.6B, mxbai-embed-large-v1\n2400 × 48 = 115,200 query–candidate trials per model')
box(1, 31, 31, 26, 'Qdrant 1.15.5 (primary)',
    'Stratified sample by exposure class\n6329 design-weighted trials\n\nExact Float32 → Float32 HNSW\n→ binary-collection traversal\n→ binary HNSW with rescoring\n\nBidirectional turnover, path\ndecomposition, cluster bootstrap', '#eaf1fb', '#3274d0')
box(34.5, 31, 31, 26, 'NumPy reference',
    'Exact binary retrieval\nwith Float32 rescoring\n\nClean Recall@5 vs Float32\nclean top-5 churn\n\nChurn-matched Gaussian\nnegative controls\n(2000 resamples)', '#fcefe6', '#d9692b')
box(68, 31, 31, 26, 'Answer level (selected)',
    '660 outcome-selected cases\n× 4 contexts = 2640 answers\n\nQwen2.5-7B-Instruct\n(greedy, 48 tokens)\n\nTwo blinded AI judges, two more\nfor 64 flagged items; assertion\nrates with label-uncertainty bounds', '#e8f5ee', '#23a06b')
box(1, 12.5, 43, 15, 'BGE-M3 diagnostics',
    'Two rebuilds per precision: 28 builds, 1821 trials\n40 outcome-selected trials: single-candidate\nrebuilds, 80 builds')
box(56, 12.5, 43, 15, 'Supplementary study (Appendix B)',
    'Same embeddings, clean retrieval, no attack passages\nFP32, FP16, INT8, INT4 and binary\nexact search and FAISS IVF, two builds')
box(14, 0.8, 72, 8.4, 'Outcome', 'Configuration-dependent audit transfer, reported in both directions', '#fff7e0', '#c99a14')
arrow(50, 79, 50, 74.4)
for x in (16.5, 50, 83.5): arrow(50 if x == 50 else (40 if x < 50 else 60), 63, x, 57.4)
arrow(16.5, 31, 16.5, 27.9); arrow(50, 31, 50, 9.6); arrow(22.5, 12.5, 22.5, 9.6); arrow(77.5, 12.5, 77.5, 9.6)
save(fig, 'fig1')

# ---------- Figure 2: bidirectional transitions ----------
d = json.load(open(pdj)); keys = [('bge-m3', 'BGE-M3'), ('qwen3-emb-0.6b', 'Qwen3'), ('mxbai-large', 'mxbai')]
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for i, (k, name) in enumerate(keys):
    x = d[k]['f32_exact->bq_ann']; new, lost = 100 * x['new_share'], 100 * x['lost_share']; net = new - lost
    ax.barh(i, new, color=C[i], height=0.55); ax.barh(i, -lost, color=C[i], alpha=0.45, height=0.55)
    ax.plot(net, i, 'D', color='black', ms=5, zorder=3)
    ax.text(new + 0.06, i, f'+{new:.2f}', va='center', fontsize=7.5)
    ax.text(-lost - 0.06, i, f'−{lost:.2f}', va='center', ha='right', fontsize=7.5)
    ax.text(3.35, i, f'τ = {new + lost:.2f}%   Δ = {net:+.2f} pp'.replace('-', '−'), va='center', fontsize=7.5)
ax.axvline(0, color='#444', lw=0.8); ax.set_yticks(range(3)); ax.set_yticklabels([n for _, n in keys]); ax.invert_yaxis()
ax.set_xlim(-3.2, 5.6); ax.set_xticks([-3, -2, -1, 0, 1]); ax.set_xticklabels(['−3', '−2', '−1', '0', '+1'])
ax.set_xlabel('Share of all weighted trials (%): lost exposure (left), newly exposed (right); ◆ net change')
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.tight_layout(); save(fig, 'fig2')

# ---------- Figure 5: rebuild diagnostics ----------
stats_path = Path(__file__).resolve().parents[2] / 'mechanism' / 'M1_STATISTICS.json'
stats = json.loads(stats_path.read_text(encoding='utf-8'))
historical = stats['historical_design_weighted_context']['hnsw']['net_change']
n_trials = historical['n_units']
rows = []
for group, kind, comparisons in [
    ('within_precision', 'w', [
        ('f32_1_to_f32_2', 'Float32 rebuild 1 vs 2'),
        ('bq_1_to_bq_2', 'Binary rebuild 1 vs 2'),
    ]),
    ('between_configurations', 'x', [
        (f'f32_{i}_to_bq_{j}', f'Float32 {i} vs binary {j}')
        for i in (1, 2) for j in (1, 2)
    ]),
]:
    for key, label in comparisons:
        pair = stats[group][key]
        if pair['paired'] != n_trials or pair['discordant'] != pair['new'] + pair['lost']:
            raise ValueError(f'Inconsistent paired counts for {key}')
        net = pair['fixed_historical_weight_sensitivity']['net_change']
        rows.append((label, pair['discordant'], 100 * net, kind))
rows.append(('Original builds', stats['historical_discordant'], 100 * historical['point'], 'o'))
col = {'w': '#8a94a6', 'x': '#3274d0', 'o': '#1f3c78'}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={'width_ratios': [1.6, 1]}, sharey=True)
y = list(range(len(rows)))[::-1]
for yi, (lab, n, net, kind) in zip(y, rows):
    a1.barh(yi, n, color=col[kind], height=0.6); a1.text(n + 8, yi, str(n), va='center', fontsize=7)
    a2.plot([0, net], [yi, yi], color=col[kind], lw=1.2); a2.plot(net, yi, 'o', color=col[kind], ms=4.5)
    a2.text(net + (0.06 if net > 0 else -0.06), yi + 0.28, f'{net:+.2f}'.replace('-', '−'),
            ha='left' if net > 0 else 'right', va='center', fontsize=7)
a1.set_yticks(y); a1.set_yticklabels([r[0] for r in rows]); a1.set_xlim(0, 800)
a1.set_xlabel(f'Discordant trials (of {n_trials}, unweighted)', fontsize=9)
a2.axvline(0, color='#444', lw=0.7); a2.set_xlim(-2.0, 0.6); a2.set_xlabel('Weighted net change (pp)', fontsize=9); a2.tick_params(axis='y', length=0)
for a in (a1, a2): a.tick_params(labelsize=7)
for a in (a1, a2):
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
a1.text(-0.42, 1.02, 'a', transform=a1.transAxes, fontsize=10, fontweight='bold')
a2.text(-0.08, 1.02, 'b', transform=a2.transAxes, fontsize=10, fontweight='bold')
fig.tight_layout(w_pad=1.0); save(fig, 'fig5')

# ---------- Figure B1: precision gradient ----------
B = [r for r in csv.DictReader(open(f'{ptab}/paired_bootstrap.csv')) if r['cluster'] == 'query' and r['metric'] == 'instability5']
A = [r for r in csv.DictReader(open(f'{ptab}/ann_controls.csv')) if r['metric'] == 'instability5' and r['comparison'] == 'same_precision_rebuild0' and r['bits'] in ('32', '32.0')]
bits = [32, 16, 8, 4, 1]; labels = ['FP32', 'FP16', 'INT8', 'INT4', 'Binary']
mk = [('bge-m3', 'BGE-M3'), ('qwen3-emb-0.6b', 'Qwen3'), ('mxbai-large', 'mxbai')]
def g(m, arm, b):
    if b == 32: return 0.0
    r = [x for x in B if x['model'] == m and x['arm'] == arm and x['bits'] == str(b)]; return 100 * float(r[0]['delta'])
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for i, (m, name) in enumerate(mk):
    ax.plot(range(5), [g(m, 'exact', b) for b in bits], '-o', color=C[i], ms=4, lw=1.5, label=f'{name}, exact')
    ax.plot(range(5), [g(m, 'ann0', b) for b in bits], '--s', color=C[i], ms=3.5, lw=1.1, alpha=0.8, label=f'{name}, IVF')
    rb = [100 * float(r['mean']) for r in A if r['model'] == m]
    if rb: ax.plot([-0.15], [rb[0]], marker='<', color=C[i], ms=6, clip_on=False)
ax.text(-0.1, 11.5, 'FP32 IVF rebuild\nvs rebuild (◀)', fontsize=6.8, color='#555', ha='left')
ax.set_xticks(range(5)); ax.set_xticklabels(labels); ax.set_xlim(-0.3, 4.2); ax.set_ylim(0, 42)
ax.set_ylabel('Top-5 instability vs FP32 (%)'); ax.legend(frameon=False, ncol=3, fontsize=7, loc='upper left', bbox_to_anchor=(0.12, 1.0))
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.tight_layout(); save(fig, 'figB1')
print('ok')
