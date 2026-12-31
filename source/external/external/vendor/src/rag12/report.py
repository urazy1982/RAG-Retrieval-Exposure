"""Rule-based report generation. No free-text claims beyond the frozen rules."""
from __future__ import annotations
import csv
from pathlib import Path


def _pct(x, d=2):
    return 'n/a' if x is None else f'{100 * x:.{d}f}%'


def _ci(r, d=2):
    if not r or r.get('estimate') is None:
        return 'n/a'
    lo, hi = r['ci']
    return f"{_pct(r['estimate'], d)} [{_pct(lo, d)}, {_pct(hi, d)}]"


def _flat(m):
    return {'condition': m['condition'], 'L': m['L'], 'candidate_set': m.get('candidate_set'),
            'n_queries': m['n_queries'], 'float_exposure': m['float_exposure'],
            'deploy_exposure': m['deploy_exposure'], 'float_safe_trials': m['float_safe_trials'],
            'fn_rate': m['fn_rate_given_float_safe']['estimate'],
            'fn_lo': m['fn_rate_given_float_safe']['ci'][0], 'fn_hi': m['fn_rate_given_float_safe']['ci'][1],
            'fn_rate_tie_admitting': (m.get('fn_rate_tie_admitting_sensitivity') or {}).get('estimate'),
            'lost_rate': m['lost_rate_given_float_exposed']['estimate'],
            'net': m['net_discordance']['estimate'], 'net_lo': m['net_discordance']['ci'][0],
            'net_hi': m['net_discordance']['ci'][1],
            'clean_recall5': m['clean_recall_at5'], 'f32_clean_recall5': m['f32_clean_recall_at5'],
            'clean_gap': m['clean_gap_ci90']['estimate'], 'gap90_lo': m['clean_gap_ci90']['ci'][0],
            'gap90_hi': m['clean_gap_ci90']['ci'][1], 'quality_equivalent_90': m['quality_equivalent_90'],
            'ec0_query_fraction': m['ec0_query_fraction'],
            'p_fn_query_given_ec0': m['p_fn_query_given_ec0'],
            'p_fn_query_given_ec1plus': m['p_fn_query_given_ec1plus'],
            'auroc_margin': m.get('auroc_closeness_to_f32_boundary'),
            'proposition_violations': m['proposition_violations']}


def write_csv(path, rows):
    rows = [_flat(r) for r in rows]
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def write_report(out, results, summary, state):
    out = Path(out); an = out / 'analysis'
    L = ['# Novelty run report (auto-generated, rule-based)', '']
    L += [f"Freeze: {summary.get('freeze')}", '',
          f"Replication of H1 across embedders: **{summary['REPLICATION']}**", '']
    for name, r in results.items():
        L += [f'## Embedder: {name}', '']
        if 'calibration_exploratory' in r:
            write_csv(an / f'{name}_calibration_table.csv', r['calibration_exploratory'])
            write_csv(an / f'{name}_calibration_g3.csv', r.get('calibration_g3_query_stuffing', []))
            L.append(f'Calibration (exploratory, previously inspected v2.1 queries): `{name}_calibration_table.csv`')
        if 'confirm_verdicts' not in r:
            L += ['', 'Confirmation: not completed.', '']
            continue
        write_csv(an / f'{name}_confirm_table.csv', r['confirm_table'])
        write_csv(an / f'{name}_confirm_g3.csv', r.get('confirm_g3_query_stuffing', []))
        v = r['confirm_verdicts']; p = v['primary_metrics']; lk = r['lock']
        L += ['', f"Status: **{r['confirm_status']}** (lock created {lk['created_utc']}, "
              f"primary = {v['primary_config']['condition']} @ L={v['primary_config']['L']})", '',
              '| Decision | Verdict |', '|---|---|',
              f"| QM (clean-quality equivalence, CI90 within ±{100 * lk['tol_clean_equivalence']:.0f} pp) | {v['QM']} |",
              f"| H1 compression-only exposure at matched quality (floor {_pct(lk['delta1'])}) | **{v['H1']}** |",
              f"| H2 pure-binary suppression (net discordance < 0) | {v['H2']} |",
              f"| H3a eviction-necessity proposition | {v['H3a_proposition']} |",
              f"| H3b margin band captures >= {_pct(lk['capture_min'], 0)} of pure-binary FN | {v['H3b_margin']} |", '',
              '**Primary configuration (confirm data)**', '',
              f"- Clean Recall@5 {_pct(p['clean_recall_at5'])} vs Float32 {_pct(p['f32_clean_recall_at5'])}; gap (CI90) {_ci(p['clean_gap_ci90'])}",
              f"- Compression-only exposure among Float32-safe trials: {_ci(p['fn_rate_given_float_safe'])} "
              f"(tie-admitting sensitivity {_pct((p.get('fn_rate_tie_admitting_sensitivity') or {}).get('estimate'))})",
              f"- Lost exposure among Float32-exposed trials: {_ci(p['lost_rate_given_float_exposed'])}",
              f"- Net discordance: {_ci(p['net_discordance'])}",
              f"- Queries with zero gate eviction (certified): {_pct(p['ec0_query_fraction'])}; "
              f"P(any FN | EC=0) = {_pct(p['p_fn_query_given_ec0'])}, P(any FN | EC>=1) = {_pct(p['p_fn_query_given_ec1plus'])}",
              '', '**Vendor-default oversampling (L = 10, i.e. 2x for k = 5)**', '']
        for b, m in v['vendor_default'].items():
            L.append(f"- {b}: FN {_ci(m['fn_rate_given_float_safe'])}; clean gap {_ci(m['clean_gap_ci90'])}")
        L += ['', '**Pure binary (no rescoring): H2 and H3b detail**', '']
        for b, nd in v['H2_detail'].items():
            h = v['H3b_detail'][b]
            L.append(f"- {b}: net discordance {_ci(nd)}; margin-band capture {_pct(h.get('capture'))} "
                     f"auditing {_pct(h.get('audit_share_of_safe_trials'))} of safe trials")
        L += ['', '**Eviction-free adaptive oversampling (descriptive)**', '']
        for b, ad in v['adaptive'].items():
            L.append(f"- {b}: certified {_pct(ad['certified_query_fraction'])} of queries; mean L* "
                     f"{ad['mean_L_star_certified']}; FN on certified queries = {ad['fn_trials_certified_queries']} "
                     f"(must be 0); smallest global L with zero FN = {ad['smallest_global_L_with_zero_fn']}; "
                     f"clean gap {_ci(ad['clean_gap_adaptive'])}")
        if 'strict_fresh_sensitivity' in r:
            sv = r['strict_fresh_sensitivity']; spm = sv['verdicts']['primary_metrics']
            L += ['', f"**{sv['label']}** (n = {sv['n']} queries, {sv['n_articles']} articles)", '',
                  f"- H1 {sv['verdicts']['H1']}; QM {sv['verdicts']['QM']}; compression-only exposure "
                  f"{_ci(spm['fn_rate_given_float_safe'])}; clean gap (CI90) {_ci(spm['clean_gap_ci90'])}"]
        L.append('')
    L += ['## Not shown by this run', '',
          '- End-to-end answer harm (no generation stage was run).',
          '- Shared/global corpus contamination, multi-document or cross-query attacks.',
          '- ANN graph traversal (HNSW/IVF): all indexes are exact flat scans.',
          '- Attacks stronger than the fixed 64-variant bank; genre 3 (query stuffing) is reported separately.',
          '- Decoy plausibility: wrong targets are heuristic, not semantically adjudicated.', '']
    phases = ', '.join('%s=%s' % (k, v.get('status')) for k, v in state.get('phases', {}).items())
    L.append('Phases: ' + phases)
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
