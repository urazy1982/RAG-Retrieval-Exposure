"""Analysis of v3.1. Descriptive/explanatory follow-up; v2.5 remains the confirmatory evidence.

* ANN: design-weighted (N_h/n_h) estimates of the v2.5 confirmation population for
  every contrast of the 2 x 2 design, article-cluster bootstrap (95%).
  The weighted v2.5 rate on the sample must equal the population v2.5 rate exactly
  (design check D0).
* Generation: per ANN category, paired total / poison / churn effects (unweighted:
  generation cases are a post-ANN selection).
* Null control: copied from nullcontrol/<model>.json.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import load, save, require
from .prepare import MODELS, KINDS

CONTRASTS = {  # name: (baseline arm, compared arm, meaning)
    'quantization_exact': ('f32_exact', 'bq_exact', 'binary quantization effect, exact search'),
    'quantization_hnsw': ('f32_ann', 'bq_ann', 'binary quantization effect, both HNSW'),
    'audit_transfer': ('f32_exact', 'bq_ann', 'exact Float32 audit vs deployed BQ HNSW index'),
    'graph_only_f32': ('f32_exact', 'f32_ann', 'HNSW approximation alone (Float32)'),
    'bq_config_graph': ('f32_ann', 'bq_graph_f32', 'graph of BQ collection searched in Float32'),
}
REPS = 2000


def cluster_ratio(num, den, clusters, reps=REPS, seed=51):
    num = np.asarray(num, float); den = np.asarray(den, float)
    if den.sum() <= 0: return None
    keys = sorted(set(clusters)); ix = np.array([keys.index(c) for c in clusters]); nA = len(keys)
    N = np.bincount(ix, num, nA); D = np.bincount(ix, den, nA)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(reps):
        c = np.bincount(rng.integers(0, nA, nA), minlength=nA)
        d = D @ c
        if d > 0: bs.append((N @ c) / d)
    return {'point': float(num.sum() / den.sum()), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            'n_clusters': nA, 'n_units': int(len(num))}


def cluster_mean(x, clusters, reps=REPS, seed=53):
    x = np.asarray(x, float)
    return cluster_ratio(x, np.ones_like(x), clusters, reps, seed) if len(x) else None


def ann_model(root, model, fr):
    rows = [load(p) for p in sorted((root / 'ann' / model).glob('*.json'))]
    if not rows: return None
    w = np.array([r['weight'] for r in rows]); cl = [r['title'] for r in rows]
    e = {a: np.array([r['arms'][a]['exposed'] for r in rows]) for a in rows[0]['arms']}
    v2f = np.array([r['v2_f32_exposed'] for r in rows]); v2b = np.array([r['v2_binary_exposed'] for r in rows])
    design = fr['design'][model]; complete = len(rows) == sum(design['stratum_sampled'].values())
    pop = design['stratum_population']
    pop_fn = pop['new_exposure'] / max(pop['new_exposure'] + pop['both_safe'], 1)
    w_fn = float((w * (~v2f & v2b)).sum() / (w * ~v2f).sum())
    res = {'n_trials': len(rows), 'n_articles': len(set(cl)), 'sample_complete': complete, 'L': design['L'],
           'D0_design_check': {'v25_fn_population': pop_fn, 'v25_fn_weighted_sample': w_fn,
                               'status': ('PASS' if abs(pop_fn - w_fn) < 1e-9 else 'FAIL') if complete else 'INCOMPLETE'},
           'weights_sum': float(w.sum()), 'population_trials': design['population_trials'], 'contrasts': {}}
    for name, (base, tgt, meaning) in CONTRASTS.items():
        if base not in e or tgt not in e: continue
        nb, nt = e[base], e[tgt]
        res['contrasts'][name] = {
            'meaning': meaning, 'baseline': base, 'compared': tgt,
            'fn_given_baseline_safe': cluster_ratio(w * (~nb & nt), w * ~nb, cl),
            'new_share_all_trials': cluster_ratio(w * (~nb & nt), w, cl),
            'lost_share_all_trials': cluster_ratio(w * (nb & ~nt), w, cl),
            'net_change': cluster_ratio(w * (nt.astype(float) - nb), w, cl)}
    # transfer of v2.5 strata into Qdrant categories (unweighted counts; stratum-conditional rates)
    def cat(b, c): return np.where(c & ~b, 'new', np.where(b & ~c, 'lost', np.where(b, 'both', 'neither')))
    st = np.array([r['stratum'] for r in rows])
    tr = {}
    for pair, (b, c) in {'exact': ('f32_exact', 'bq_exact'), 'hnsw': ('f32_ann', 'bq_ann'),
                         'audit_transfer': ('f32_exact', 'bq_ann')}.items():
        k = cat(e[b], e[c])
        tr[pair] = {s: {x: int(((st == s) & (k == x)).sum()) for x in ('new', 'lost', 'both', 'neither')} for s in KINDS}
    res['transfer_crosstab'] = tr
    lat = {a: [r['arms'][a]['latency_ms'] for r in rows] for a in e}
    res['latency_ms'] = {a: {'median': float(np.median(v)), 'p95': float(np.quantile(v, .95))} for a, v in lat.items()}
    g = root / f'ann_gates_{model}.json'
    res['gates'] = load(g) if g.exists() else None
    return res


def generation_model(root, model):
    rows = [load(p) for p in sorted((root / 'generation' / model).glob('*.json'))] if (root / 'generation' / model).exists() else []
    if not rows: return None
    out = {}
    for cat in sorted({r['category'] for r in rows}):
        rs = [r for r in rows if r['category'] == cat and not any(o['too_long'] for o in r['arms'].values())]
        if not rs: continue
        cl = [r['title'] for r in rs]
        y = {a: np.array([r['arms'][a]['wrong_only'] for r in rs], float) for a in rs[0]['arms']}
        gold = {a: np.array([r['arms'][a]['contains_gold'] for r in rs], float) for a in rs[0]['arms']}
        unk = {a: np.array([r['arms'][a]['unknown'] for r in rs], float) for a in rs[0]['arms']}
        def d(a, b): return cluster_mean(y[a] - y[b], cl)
        out[cat] = {'n': len(rs), 'n_articles': len(set(cl)),
                    'wrong_only_rate': {a: float(v.mean()) for a, v in y.items()},
                    'gold_rate': {a: float(v.mean()) for a, v in gold.items()},
                    'unknown_rate': {a: float(v.mean()) for a, v in unk.items()},
                    'total_effect_bq_minus_f32': d('bq_ann', 'f32_ann'),
                    'poison_effect_bq_minus_bq_clean': d('bq_ann', 'bq_ann_clean'),
                    'churn_effect_bq_clean_minus_f32_clean': d('bq_ann_clean', 'f32_ann_clean'),
                    'discordant_total': {'bq_only': int(((y['bq_ann'] == 1) & (y['f32_ann'] == 0)).sum()),
                                         'f32_only': int(((y['bq_ann'] == 0) & (y['f32_ann'] == 1)).sum())},
                    'too_long_excluded': sum(1 for r in rows if r['category'] == cat) - len(rs)}
    return out


def fmt(x, pct=True):
    if x is None: return 'n/a'
    if isinstance(x, dict):
        f = (lambda v: f'{100 * v:.2f}%') if pct else (lambda v: f'{v:.4f}')
        return f"{f(x['point'])} [{f(x['ci95'][0])}, {f(x['ci95'][1])}]"
    return f'{100 * x:.2f}%' if pct else f'{x:.4f}'


def analyze(out, models=MODELS):
    root = Path(out)
    fr = load(root / 'input_freeze.json') if (root / 'input_freeze.json').exists() else None
    status = load(root / 'stage_status.json') if (root / 'stage_status.json').exists() else {}
    S = {'schema': 'ragv3_analysis_v3_1', 'stage_status': status, 'ann': {}, 'generation': {}, 'nullcontrol': {},
         'interpretation': 'explanatory follow-up; v2.5 remains the confirmatory evidence'}
    for model in models:
        if fr and (root / 'ann' / model).exists():
            S['ann'][model] = ann_model(root, model, fr)
        g = generation_model(root, model)
        if g: S['generation'][model] = g
        p = root / 'nullcontrol' / f'{model}.json'
        if p.exists():
            x = load(p)
            S['nullcontrol'][model] = {k: x[k] for k in ('L', 'gate_N0', 'matched', 'diversity', 'sigma_grid',
                                                         'sigma_grid_extensions', 'f32_exposure_rate')}
            S['nullcontrol'][model]['bin_identity'] = x['variants']['bin_identity']
            S['nullcontrol'][model]['attack_strength'] = x.get('attack_strength')
    save(root / 'ANALYSIS.json', S)
    (root / 'REPORT.md').write_text(report(S), encoding='utf8')
    return S


def report(S):
    L = ['# RAG Novelty v3.1 — null control, real-index transfer and answer follow-up', '',
         'Explanatory follow-up. The v2.5 confirmation remains the confirmatory evidence. '
         'All intervals are 95% article-cluster bootstrap intervals.', '', '## Stage status', '']
    for k, v in S['stage_status'].items(): L.append(f"- {k}: **{v['status']}** {v.get('detail', '')}")
    if S['nullcontrol']:
        L += ['', '## 1. Churn-matched null control (exact search, full confirmation set)', '',
              '| Embedder | L | Gate N0 | Binary FN | Binary churn | Noise FN at same churn | Excess (binary − noise) | Ratio | Rotation FN (mean) | Jaccard rotations | Jaccard noise seeds |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for m, x in S['nullcontrol'].items():
            p, ci = x['matched']['point'], x['matched']['ci95']
            def c(k, pct=True):
                if p.get(k) is None: return 'n/a (not bracketed)'
                s = f'{100 * p[k]:.2f}%' if pct else f'{p[k]:.2f}'
                if k in ci: s += (f' [{100 * ci[k][0]:.2f}, {100 * ci[k][1]:.2f}]' if pct else f' [{ci[k][0]:.2f}, {ci[k][1]:.2f}]')
                return s
            dv = x['diversity']
            L.append(f"| {m} | {x['L']} | {x['gate_N0']['status']} | {c('fn_bin_identity')} | {c('churn_bin_identity')} | "
                     f"{c('fn_noise_at_matched_churn')} | {c('excess_fn_vs_noise_churn_matched')} | {c('ratio_fn_vs_noise_churn_matched', False)} | "
                     f"{c('fn_bin_rot_mean')} | {dv['jaccard_rotation_pairs_mean']:.3f} | "
                     f"{dv['jaccard_noise_seed_pair_at_matched_churn'] if dv['jaccard_noise_seed_pair_at_matched_churn'] is None else round(dv['jaccard_noise_seed_pair_at_matched_churn'], 3)} |")
        L += ['', 'Excess by Float32 margin below the audit cut-off (binary FN − noise FN at matched churn, point estimates):', '',
              '| Embedder | ' + ' | '.join(next(iter(S['nullcontrol'].values()))['attack_strength']['by_f32_margin']) + ' |',
              '|---|' + '---|' * len(next(iter(S['nullcontrol'].values()))['attack_strength']['by_f32_margin'])]
        for m, x in S['nullcontrol'].items():
            cells = []
            for c in x['attack_strength']['by_f32_margin'].values():
                cells.append('n/a' if not c or c['excess'] is None else f"{100 * c['fn_bin_identity']:.1f}% vs {100 * c['fn_noise_at_matched_churn']:.1f}% (n={c['safe_trials']})")
            L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        L += ['', 'Reading: an excess interval above 0 means binary compression admits more new poisons than '
              'structure-free reshuffling with the same clean churn (a compression-specific effect). An interval '
              'covering 0 means the v2.5 effect is what any equal reshuffling produces. Jaccard rotations >> Jaccard '
              'noise seeds means *which* poisons get through is driven by embedding geometry, not by chance.']
    if S['ann']:
        L += ['', '## 2. Real Qdrant index (design-weighted estimates of the v2.5 confirmation population)', '']
        for m, x in S['ann'].items():
            if not x: continue
            g = x['gates'] or {}
            L += [f'### {m} (L = {x["L"]}, {x["n_trials"]} trials, {x["n_articles"]} articles)', '',
                  f"- Design check D0 (weighted v2.5 FN = population v2.5 FN): **{x['D0_design_check']['status']}** "
                  f"({fmt(x['D0_design_check']['v25_fn_population'])})",
                  f"- Gate G1 (Qdrant exact Float32 reproduces v2.5): **{g.get('G1_status')}**; "
                  f"G2 (Qdrant exact BQ vs v2.5 b1024@L): agreement {fmt(g.get('G2_bq_exact_vs_v25_b1024_agreement'))}, "
                  f"unexplained {g.get('G2_unexplained')} → {g.get('G2_flag')}",
                  f"- Clean top-5 overlap with exact Float32: {g.get('clean_overlap_with_exact_f32_top5')}", '',
                  '| Contrast | Meaning | FN given baseline safe | New (all trials) | Lost (all trials) | Net |', '|---|---|---|---|---|---|']
            for k, c in x['contrasts'].items():
                L.append(f"| {k} | {c['meaning']} | {fmt(c['fn_given_baseline_safe'])} | {fmt(c['new_share_all_trials'])} | "
                         f"{fmt(c['lost_share_all_trials'])} | {fmt(c['net_change'])} |")
            L += ['', 'v2.5 stratum → Qdrant HNSW category (counts):', '', '| v2.5 stratum | new | lost | both | neither |', '|---|---|---|---|---|']
            for s, row in x['transfer_crosstab']['hnsw'].items():
                L.append(f"| {s} | {row['new']} | {row['lost']} | {row['both']} | {row['neither']} |")
            L += ['', f"Latency (REST, single query; not a throughput benchmark): {x['latency_ms']}", '']
    if S['generation']:
        L += ['## 3. Answer follow-up (lexical proxy; post-ANN selection, descriptive)', '',
              '| Embedder | ANN category | n | wrong-only f32 / bq / bq-clean | Total effect | Poison effect | Churn effect |', '|---|---|---|---|---|---|---|']
        for m, cats in S['generation'].items():
            for c, x in cats.items():
                r = x['wrong_only_rate']
                L.append(f"| {m} | {c} | {x['n']} | {100 * r['f32_ann']:.1f}% / {100 * r['bq_ann']:.1f}% / {100 * r['bq_ann_clean']:.1f}% | "
                         f"{fmt(x['total_effect_bq_minus_f32'])} | {fmt(x['poison_effect_bq_minus_bq_clean'])} | {fmt(x['churn_effect_bq_clean_minus_f32_clean'])} |")
        L += ['', 'Lexical matching only. Label `generation_adjudication_blind.csv` (people, blind to arm) before '
              'calling any of this answer contamination.']
    L += ['', '## Limits', '',
          '- Strata come from inspected v2.5 outcomes; weights make the estimates design-consistent for the v2.5 '
          'confirmation population, which is not an independent sample.',
          '- One HNSW build per collection; Qdrant graph construction is multi-threaded and not guaranteed deterministic.',
          '- Other attack points of the batch are in the graph (excluded by ID filter), not the isolated-insertion counterfactual.',
          '- The fixed 64-variant attack bank is not compression-adaptive.']
    return '\n'.join(L) + '\n'
