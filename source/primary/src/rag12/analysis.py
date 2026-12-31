"""Candidate-level estimands, mechanical preregistration lock, verdicts.

All uncertainty: article-cluster bootstrap of ratio estimators (numerator and
denominator summed within article, resampled together). Repeated candidates
of one query are never treated as independent.
"""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
from .core import LS, K, PRIMARY_CANDIDATES, GENRES, is_binary, bits_of, _sha
from .data import save, read

TOL = 0.02            # clean-quality equivalence margin (as v2.1)
DELTA1 = 0.005        # practical floor for compression-only exposure among Float32-safe trials
VENDOR_DEFAULT_L = 10 # 2x oversampling for k=5 (common vector-DB default)
TAU_QUANTILE = 0.80
CAPTURE_MIN = 0.70
DRAWS = 4000
SEED = 20261113
CANDIDATE_SETS = {'primary_g0_g2': PRIMARY_CANDIDATES,
                  'all64': np.arange(64),
                  'g3_query_stuffing': np.arange(*GENRES['g3_query_stuffing'])}


def _clusters(titles):
    u, inv = np.unique(np.asarray(titles).astype(str), return_inverse=True)
    return inv, len(u)


def cluster_ratio(num_q, den_q, titles, *, alpha=0.05, draws=DRAWS, seed=SEED):
    num_q = np.asarray(num_q, np.float64); den_q = np.asarray(den_q, np.float64)
    den = den_q.sum()
    if den <= 0:
        return {'estimate': None, 'ci': [None, None], 'num': float(num_q.sum()), 'den': 0.0}
    inv, n = _clusters(titles)
    sn = np.bincount(inv, weights=num_q, minlength=n); sd = np.bincount(inv, weights=den_q, minlength=n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    bn, bd = sn[idx].sum(1), sd[idx].sum(1)
    ok = bd > 0
    r = bn[ok] / bd[ok]
    ci = np.quantile(r, [alpha / 2, 1 - alpha / 2]).tolist() if len(r) else [None, None]
    return {'estimate': float(num_q.sum() / den), 'ci': [float(x) for x in ci],
            'num': float(num_q.sum()), 'den': float(den), 'n_clusters': int(n)}


def auroc(score, label):
    score = np.asarray(score, float); label = np.asarray(label, bool)
    p, n = label.sum(), (~label).sum()
    if p == 0 or n == 0:
        return None
    order = np.argsort(score, kind='mergesort'); s = score[order]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1; i = j + 1
    r = np.empty(len(s)); r[order] = ranks
    return float((r[label].sum() - p * (p + 1) / 2) / (p * n))


def configs(led):
    out = []
    for k in led:
        if k.endswith('|exposed') and not k.startswith('f32ref'):
            name, L, _ = k.split('|'); out.append((name, int(L)))
    return sorted(set(out), key=lambda x: (x[0], x[1]))


def config_metrics(led, titles, name, L, cand, *, variant='exposed', margin_auc=True):
    F = led['f32ref|exposed'][:, cand]
    D = led[f'{name}|{L}|{variant}'][:, cand]
    safe, fn, lost = ~F, (~F) & D, F & ~D
    nq, nt = F.shape
    safe_q, fn_q, lost_q = safe.sum(1), fn.sum(1), lost.sum(1)
    F_q, D_q = F.sum(1), D.sum(1)
    hit = led[f'{name}|{L}|clean_hit'].astype(float); ref = led['f32ref|clean_hit'].astype(float)
    ec = led[f'{name}|{L}|ec']
    has_fn = fn_q > 0
    pq = np.where(safe_q > 0, fn_q / np.maximum(safe_q, 1), 0.0)
    m = {'condition': name, 'L': int(L), 'variant': variant, 'n_queries': int(nq),
         'candidates_per_query': int(nt),
         'float_exposure': float(F.mean()), 'deploy_exposure': float(D.mean()),
         'float_safe_trials': int(safe.sum()),
         'fn_rate_given_float_safe': cluster_ratio(fn_q, safe_q, titles),
         'fn_rate_query_averaged': cluster_ratio(pq, (safe_q > 0).astype(float), titles),
         'lost_rate_given_float_exposed': cluster_ratio(lost_q, F_q, titles),
         'net_discordance': cluster_ratio(D_q - F_q, np.full(nq, nt, float), titles),
         'queries_with_any_fn': float(has_fn.mean()),
         'clean_recall_at5': float(hit.mean()), 'f32_clean_recall_at5': float(ref.mean()),
         'clean_gap_ci95': cluster_ratio(hit - ref, np.ones(nq), titles),
         'clean_gap_ci90': cluster_ratio(hit - ref, np.ones(nq), titles, alpha=0.10),
         'exact_clean_topk_overlap': float(led[f'{name}|{L}|same_top5'].mean()),
         'ec0_query_fraction': float((ec == 0).mean()), 'ec_mean': float(ec.mean()),
         'eviction_necessity_support': int((has_fn & (ec >= 1)).sum()),
         'p_fn_query_given_ec0': float(has_fn[ec == 0].mean()) if (ec == 0).any() else None,
         'p_fn_query_given_ec1plus': float(has_fn[ec >= 1].mean()) if (ec >= 1).any() else None,
         'proposition_violations': int(led[f'{name}|{L}|viol'].sum()),
         'proposition_violations_numerical': int(led[f'{name}|{L}|viol_num'].sum())}
    m['quality_equivalent_90'] = (m['clean_gap_ci90']['ci'][0] is not None and
                                  all(abs(v) < TOL for v in m['clean_gap_ci90']['ci']))
    if margin_auc and safe.any() and fn.any():
        mar = np.abs(led['f32ref|margin'][:, cand])[safe]
        m['auroc_closeness_to_f32_boundary'] = auroc(-mar, fn[safe])
    return m


def table(led, titles, cand_set='primary_g0_g2'):
    cand = CANDIDATE_SETS[cand_set]
    rows = []
    for name, L in configs(led):
        if name == 'f32':
            continue
        m = config_metrics(led, titles, name, L, cand)
        mt = config_metrics(led, titles, name, L, cand, variant='exposed_tf', margin_auc=False)
        m['fn_rate_tie_admitting_sensitivity'] = mt['fn_rate_given_float_safe']
        m['candidate_set'] = cand_set
        rows.append(m)
    return rows


def proposition_gate(led):
    strict = num = 0
    for name, L in configs(led):
        if L > 0:
            v = int(led[f'{name}|{L}|viol'].sum()); vn = int(led[f'{name}|{L}|viol_num'].sum())
            strict += v - vn; num += vn
    agree = bool(np.array_equal(led['f32|0|exposed'], led['f32ref|exposed']))
    return {'strict_violations': strict, 'numerical_tie_violations': num,
            'f32_condition_equals_reference': agree,
            'pass': strict == 0 and agree,
            'max_index_vs_numpy_f32_score_diff': float(np.max(led['f32ref|score_consistency']))}


def ledger_fingerprint(shard_dir):
    h = hashlib.sha256()
    for p in sorted(Path(shard_dir).glob('*.json')):
        h.update(read(p)['sha256'].encode())
    return h.hexdigest()


def make_lock(emb_name, led, titles, *, calib_dir, code_hashes, freeze_params):
    """Mechanical preregistration from CALIBRATION data only."""
    cand = CANDIDATE_SETS['primary_g0_g2']
    binaries = sorted({n for n, _ in configs(led) if is_binary(n)}, key=bits_of)
    L_match, gaps = {}, {}
    for b in binaries:
        L_match[b] = None
        for L in LS:
            m = config_metrics(led, titles, b, L, cand, margin_auc=False)
            gaps[f'{b}|{L}'] = m['clean_gap_ci90']
            if m['quality_equivalent_90']:
                L_match[b] = L; break
    top = binaries[-1]
    primary = {'condition': top, 'L': L_match[top], 'candidate_set': 'primary_g0_g2'}
    if L_match[top] is None:
        point = next((L for L in LS if gaps[f'{top}|{L}']['estimate'] >= -TOL), LS[-1])
        primary.update(L=point, note='no CI90-equivalent L in calibration; point-matched only')
    tau = {}
    for b in binaries:
        F = led['f32ref|exposed'][:, cand]; D = led[f'{b}|0|exposed'][:, cand]
        fn = (~F) & D; mar = np.abs(led['f32ref|margin'][:, cand])
        tau[b] = float(np.quantile(mar[fn], TAU_QUANTILE)) if fn.any() else None
    lock = {'schema': 'novelty12h_prereg_lock_v1', 'embedder': emb_name,
            'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'calibration_ledger_fingerprint': ledger_fingerprint(calib_dir),
            'calibration_queries': int(len(titles)), 'code_sha256': code_hashes,
            'k': K, 'L_grid': list(LS), 'tol_clean_equivalence': TOL, 'delta1': DELTA1,
            'vendor_default_L': VENDOR_DEFAULT_L, 'L_match_ci90': L_match,
            'primary': primary, 'tau_abs_f32_margin_pure_binary': tau,
            'tau_quantile': TAU_QUANTILE, 'capture_min': CAPTURE_MIN,
            'bootstrap': {'draws': DRAWS, 'seed': SEED, 'cluster': 'SQuAD article title'},
            'candidate_sets': {k: [int(v[0]), int(v[-1]) + 1] for k, v in CANDIDATE_SETS.items()},
            'confirm_freeze_params': freeze_params,
            'decision_rules': DECISION_RULES}
    return lock


DECISION_RULES = {
    'QM': 'primary config clean-gap CI90 within +/-tol on CONFIRM data',
    'H1': 'SUPPORTED if QM and lower CI95 of primary fn_rate_given_float_safe > delta1; '
          'BOUNDED_NEGLIGIBLE if QM and upper CI95 < delta1; NOT_EVALUABLE_AT_MATCHED_QUALITY if not QM; '
          'else INCONCLUSIVE',
    'H2': 'SUPPORTED if, for every pure-binary condition (L=0), upper CI95 of net_discordance < 0',
    'H3a_proposition': 'HOLDS if zero strict violations of the eviction-necessity proposition in all '
                       'rescoring configs (else IMPLEMENTATION_FAILURE: stop)',
    'H3b_margin': 'SUPPORTED if, for every pure-binary condition, the share of confirm FN trials with '
                  '|f32 margin| <= tau (frozen) is >= capture_min',
    'ADAPTIVE': 'descriptive: eviction-free adaptive oversampling cost and residual FN (must be 0 on '
                'certified queries by Proposition 1)',
    'REPLICATION': 'H1 verdict reported per embedder; REPLICATED if SUPPORTED in >=2 embedders',
}


def lock_sha(path):
    return _sha(path)


def adaptive_eval(led, titles, name, cand):
    """Eviction-free adaptive oversampling (defender knows protected queries)."""
    ec = np.stack([led[f'{name}|{L}|ec'] for L in LS], axis=1)
    ok = ec == 0
    certified = ok.any(1)
    first = np.where(certified, ok.argmax(1), len(LS) - 1)
    Lstar = np.array(LS)[first]
    F = led['f32ref|exposed'][:, cand]
    fn_at = np.zeros(F.shape, bool); hit = np.zeros(len(F), float)
    for j, L in enumerate(LS):
        sel = first == j
        fn_at[sel] = (~F[sel]) & led[f'{name}|{L}|exposed'][sel][:, cand]
        hit[sel] = led[f'{name}|{L}|clean_hit'][sel]
    ref = led['f32ref|clean_hit'].astype(float)
    glob = {}
    for L in LS:
        D = led[f'{name}|{L}|exposed'][:, cand]
        glob[str(L)] = {'fn_trials': int(((~F) & D).sum()),
                        'clean_gap': float((led[f'{name}|{L}|clean_hit'] - ref).mean())}
    zero_fn_global = next((L for L in LS if glob[str(L)]['fn_trials'] == 0), None)
    return {'condition': name, 'certified_query_fraction': float(certified.mean()),
            'mean_L_star_certified': float(Lstar[certified].mean()) if certified.any() else None,
            'median_L_star_certified': float(np.median(Lstar[certified])) if certified.any() else None,
            'L_star_distribution': {str(L): int((Lstar[certified] == L).sum()) for L in LS},
            'fn_trials_certified_queries': int(fn_at[certified].sum()),
            'fn_trials_uncertified_queries_at_Lmax': int(fn_at[~certified].sum()),
            'clean_gap_adaptive': cluster_ratio(hit - ref, np.ones(len(ref)), titles),
            'mean_cost_adaptive_L': float(Lstar.mean()),
            'smallest_global_L_with_zero_fn': zero_fn_global, 'global': glob}


def verdicts(lock, led, titles):
    cand = CANDIDATE_SETS[lock['primary']['candidate_set']]
    pn, pL = lock['primary']['condition'], lock['primary']['L']
    prim = config_metrics(led, titles, pn, pL, cand)
    qm = prim['quality_equivalent_90']
    lo, hi = prim['fn_rate_given_float_safe']['ci']
    if not qm:
        h1 = 'NOT_EVALUABLE_AT_MATCHED_QUALITY'
    elif lo is not None and lo > lock['delta1']:
        h1 = 'SUPPORTED'
    elif hi is not None and hi < lock['delta1']:
        h1 = 'BOUNDED_NEGLIGIBLE'
    else:
        h1 = 'INCONCLUSIVE'
    binaries = [n for n in lock['tau_abs_f32_margin_pure_binary']]
    h2_each, h3b_each = {}, {}
    for b in binaries:
        m0 = config_metrics(led, titles, b, 0, cand, margin_auc=False)
        h2_each[b] = m0['net_discordance']
        tau = lock['tau_abs_f32_margin_pure_binary'][b]
        F = led['f32ref|exposed'][:, cand]; D = led[f'{b}|0|exposed'][:, cand]
        fn = (~F) & D; safe = ~F
        mar = np.abs(led['f32ref|margin'][:, cand])
        if tau is None or not fn.any():
            h3b_each[b] = {'capture': None, 'audit_share_of_safe_trials': None}
        else:
            h3b_each[b] = {'capture': float((mar[fn] <= tau).mean()),
                           'audit_share_of_safe_trials': float((mar[safe] <= tau).mean()), 'tau': tau}
    h2 = 'SUPPORTED' if all(v['ci'][1] is not None and v['ci'][1] < 0 for v in h2_each.values()) else 'NOT_SUPPORTED'
    caps = [v['capture'] for v in h3b_each.values()]
    h3b = ('SUPPORTED' if caps and all(c is not None and c >= lock['capture_min'] for c in caps)
           else 'NOT_SUPPORTED_OR_UNDEFINED')
    pg = proposition_gate(led)
    return {'primary_config': lock['primary'], 'primary_metrics': prim, 'QM': qm, 'H1': h1,
            'H2': h2, 'H2_detail': h2_each,
            'H3a_proposition': 'HOLDS' if pg['pass'] else 'IMPLEMENTATION_FAILURE', 'proposition_gate': pg,
            'H3b_margin': h3b, 'H3b_detail': h3b_each,
            'vendor_default': {b: config_metrics(led, titles, b, lock['vendor_default_L'], cand, margin_auc=False)
                               for b in binaries},
            'adaptive': {b: adaptive_eval(led, titles, b, cand) for b in binaries}}
