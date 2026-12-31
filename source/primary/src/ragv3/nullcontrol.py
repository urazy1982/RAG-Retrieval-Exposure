"""Churn-matched null control. CPU only, exact search, whole v2.5 confirmation set.

Question: at the same amount of clean-ranking churn, does 1-bit compression
produce more compression-only exposures than a generic, non-compressive
perturbation of the first-stage ranking would?

For every embedder, with its locked v2.5 operating point L (two-stage search:
first stage selects L, exact Float32 rescoring returns k=5), the first stage is
replaced by:

* ``bin_identity``   - sign bits of the leading 1024 dims (the v2.5 b1024
  scorer). Must reproduce the stored v2.5 b1024@L exposures (gate N0).
* ``bin_rot<r>``     - (16 rotations) sign bits after a random orthogonal rotation (same
  1024-bit budget, different hyperplanes). Shows how much the identity of the
  exposed poisons depends on the particular binary code.
* ``noise_<j>_<s>``  - exact Float32 score plus i.i.d. Gaussian noise
  (sd sigma_j, seed s) on every document and candidate score. Non-compressive,
  structure-free reshuffling. The sigma grid is fixed in advance and is only
  extended (never searched) when it does not bracket the binary churn.
* ``f32_check``      - sigma = 0; must give zero compression-only exposures.

Matching uses clean-ranking churn (1 - share of queries whose final clean top-5
equals the exact Float32 top-5). Churn involves no poison candidate, so
matching on it does not look at exposure outcomes. Clean recall@5 matching is
reported as a secondary analysis.

The same v2.1 reference functions (``gate_and_rerank``, ``expose_f32``) that
produced v2.5 are used, so every variant shares v2.5 exposure semantics.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from rag12.core import gate_and_rerank, expose_f32, LS
from .common import load, save, sha, require, K, PRIMARY, NUM_TOL
from .prepare import read_array, corpus_paths, read_lock, MODELS

SIGMAS = (0.0025, 0.004, 0.006, 0.009, 0.0135, 0.02, 0.03, 0.045, 0.0675, 0.1)
NOISE_SEEDS = (0, 1, 2, 3)
ROTATIONS = 16
BITS = 1024
BOOT = 2000


def load_confirm(v2, model, n):
    """Q (n,d), A (n,48,d) and Float32 candidate scores computed exactly as v2.5 did."""
    Q, A, F = [], [], []
    for start in range(0, n, 20):
        with read_array(v2, model, 'confirm_emb', start) as z:
            q = np.ascontiguousarray(z['q'], dtype=np.float32)
            a = np.ascontiguousarray(z['a'], dtype=np.float32)
        F.append(np.einsum('qd,qwd->qw', q, a).astype('float32')[:, :PRIMARY])
        Q.append(q); A.append(np.ascontiguousarray(a[:, :PRIMARY]))
    return np.concatenate(Q), np.concatenate(A), np.concatenate(F)


def v25_arrays(v2, model, n, keys):
    out = {k: [] for k in keys}
    for start in range(0, n, 20):
        with read_array(v2, model, 'confirm_scores', start) as z:
            for k in keys:
                if k in z.files:
                    out[k].append(np.asarray(z[k]))
    return {k: np.concatenate(v) for k, v in out.items() if v}


def topk_ties_by_id(S, depth, higher):
    """Top `depth` ids per row; score order, ties broken by ascending id (NumpyBackend/FAISS-flat rule)."""
    X = -S if higher else S
    kth = np.partition(X, depth - 1, axis=1)[:, depth - 1]
    out = np.empty((S.shape[0], depth), np.int64)
    for r in range(S.shape[0]):
        idx = np.flatnonzero(X[r] <= kth[r])
        out[r] = idx[np.argsort(X[r, idx], kind='stable')[:depth]]
    return out


def signs(X):
    return np.where(np.asarray(X)[..., :BITS] > 0, np.float32(1), np.float32(-1))


def rotation(d, seed):
    g = np.random.default_rng([20261114, seed]).standard_normal((d, d))
    q, r = np.linalg.qr(g)
    return (q * np.sign(np.diag(r))).astype(np.float32)


def f32_reference(V, Q, F, chunk):
    n = Q.shape[0]
    top = np.empty((n, K), np.int64); fex = np.empty((n, PRIMARY), bool); margin = np.empty((n, PRIMARY), np.float32)
    for s in range(0, n, chunk):
        S = Q[s:s + chunk] @ V.T
        ids = topk_ties_by_id(S, K, True)
        top[s:s + chunk] = ids
        for r in range(ids.shape[0]):
            b = S[r, ids[r]]
            margin[s + r] = F[s + r] - b[K - 1]
            fex[s + r] = expose_f32(b, F[s + r], k=K)[0]
    return top, fex, margin


def run_variant(spec, V, Q, A, F, top, gold, L, chunk, Vcode=None, Acode=None):
    n = Q.shape[0]
    ex = np.zeros((n, PRIMARY), bool)
    same = np.zeros(n, bool); overlap = np.zeros(n, np.float32); recall = np.zeros(n, bool)
    higher = spec['kind'] != 'binary'
    for s in range(0, n, chunk):
        q = Q[s:s + chunk]
        if spec['kind'] == 'binary':
            qc = signs(q @ spec['R']) if spec['R'] is not None else signs(q)
            S1 = (BITS - qc @ Vcode.T) * np.float32(0.5)
            G1 = (BITS - np.einsum('qd,qwd->qw', qc, Acode[s:s + chunk])) * np.float32(0.5)
        else:
            S1 = q @ V.T
            G1 = F[s:s + chunk].copy()
            if spec['sigma'] > 0:
                rng = np.random.default_rng([7713, spec['j'], spec['seed'], s])
                S1 = S1 + np.float32(spec['sigma']) * rng.standard_normal(S1.shape, dtype=np.float32)
                G1 = G1 + np.float32(spec['sigma']) * rng.standard_normal(G1.shape, dtype=np.float32)
        ids = topk_ties_by_id(S1, L + 1, higher)
        for r in range(ids.shape[0]):
            i = s + r; gi = ids[r]
            rdoc = (np.asarray(V[gi], dtype=np.float32) @ Q[i]).astype(np.float32)
            hit, _, _, _ = gate_and_rerank(S1[r, gi], gi, rdoc, G1[r], F[i], L, higher=higher, k=K)
            ex[i] = hit
            keep = np.argsort(-rdoc[:L], kind='stable')[:K]
            clean = set(int(x) for x in gi[keep]); ref = set(int(x) for x in top[i])
            same[i] = clean == ref; overlap[i] = len(clean & ref) / K; recall[i] = gold[i] in clean
    return {'exposed': ex, 'same_top5': same, 'overlap': overlap, 'recall': recall}


def variant_specs(d, sigmas=SIGMAS, seeds=NOISE_SEEDS, rotations=ROTATIONS, start_j=0):
    specs = [{'name': 'f32_check', 'kind': 'noise', 'sigma': 0.0, 'j': -1, 'seed': 0}]
    specs.append({'name': 'bin_identity', 'kind': 'binary', 'R': None})
    for r in range(1, rotations + 1):
        specs.append({'name': f'bin_rot{r}', 'kind': 'binary', 'R_seed': r})
    for j, sg in enumerate(sigmas, start=start_j):
        for sd in seeds:
            specs.append({'name': f'noise_{j}_{sd}', 'kind': 'noise', 'sigma': float(sg), 'j': j, 'seed': sd})
    return specs


def metrics(fex, res):
    new = (~fex) & res['exposed']; lost = fex & ~res['exposed']
    safe = (~fex).sum()
    return {'fn_rate': float(new.sum() / max(safe, 1)), 'new_share_all_trials': float(new.mean()),
            'lost_share_all_trials': float(lost.mean()), 'net_change': float(res['exposed'].mean() - fex.mean()),
            'queries_with_new': float(new.any(1).mean()), 'churn': float(1 - res['same_top5'].mean()),
            'top5_overlap': float(res['overlap'].mean()), 'clean_recall5': float(res['recall'].mean())}


def gate_n0(fex, ident, v25, L):
    """Reproduce stored v2.5 arrays. Mismatches are explained only by recorded numerical/gate ties."""
    margin = np.asarray(v25['f32ref__margin'])[:, :PRIMARY]
    gm0 = np.asarray(v25[f'b1024__{L}__gate_margin']) == 0
    f_v = np.asarray(v25['f32ref__exposed'])[:, :PRIMARY]
    b_v = np.asarray(v25[f'b1024__{L}__exposed'])[:, :PRIMARY]
    tie = np.asarray(v25[f'b1024__{L}__tie'])[:, :PRIMARY]
    s_v = np.asarray(v25[f'b1024__{L}__same_top5'])
    fmis = fex != f_v
    f_unexpl = fmis & (np.abs(margin) > NUM_TOL)
    bmis = ident['exposed'] != b_v
    b_unexpl = bmis & ~gm0[:, None] & ~tie & (np.abs(margin) > NUM_TOL)
    smis = ident['same_top5'] != s_v
    s_unexpl = smis & ~gm0
    out = {'f32_mismatch': int(fmis.sum()), 'f32_unexplained': int(f_unexpl.sum()),
           'b1024_mismatch': int(bmis.sum()), 'b1024_unexplained': int(b_unexpl.sum()),
           'same_top5_mismatch': int(smis.sum()), 'same_top5_unexplained': int(s_unexpl.sum()),
           'trials': int(fex.size)}
    out['status'] = 'PASS' if (out['f32_unexplained'] == 0 and out['b1024_unexplained'] == 0
                               and out['same_top5_unexplained'] == 0) else 'FAIL'
    return out


def v25_dose_points(fex_v, v25):
    pts = []
    for c in ('sq8', 'b256', 'b512', 'b1024'):
        for L in ((0,) if c == 'sq8' else LS):
            ek, sk, hk = f'{c}__{L}__exposed', f'{c}__{L}__same_top5', f'{c}__{L}__clean_hit'
            if ek not in v25 or sk not in v25: continue
            ex = np.asarray(v25[ek])[:, :PRIMARY]
            res = {'exposed': ex, 'same_top5': np.asarray(v25[sk]), 'overlap': np.full(ex.shape[0], np.nan),
                   'recall': np.asarray(v25[hk]) if hk in v25 else np.full(ex.shape[0], np.nan)}
            m = metrics(fex_v, res); m.update({'condition': c, 'L': L}); m.pop('top5_overlap')
            pts.append(m)
    return pts


def jaccard(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else None


def interp_at(x_pts, y_pts, x0):
    o = np.argsort(x_pts); x = np.asarray(x_pts)[o]; y = np.asarray(y_pts)[o]
    if not (x[0] <= x0 <= x[-1]): return None
    return float(np.interp(x0, x, y))


def summarize(names, fex, results, titles, boot=BOOT, seed=97):
    """Point estimates and article-cluster bootstrap for matched contrasts."""
    arts = sorted(set(titles)); aix = np.array([arts.index(t) for t in titles]); nA = len(arts)
    safe_q = (~fex).sum(1).astype(float)
    Asafe = np.bincount(aix, safe_q, nA); Anq = np.bincount(aix, minlength=nA).astype(float)
    Anew, Asame, Arec = {}, {}, {}
    for v in names:
        r = results[v]
        Anew[v] = np.bincount(aix, ((~fex) & r['exposed']).sum(1).astype(float), nA)
        Asame[v] = np.bincount(aix, r['same_top5'].astype(float), nA)
        Arec[v] = np.bincount(aix, r['recall'].astype(float), nA)
    noise = [v for v in names if v.startswith('noise_')]
    rots = [v for v in names if v.startswith('bin_rot')]

    def stats(c):
        fn = {v: (Anew[v] @ c) / max(Asafe @ c, 1e-12) for v in names}
        ch = {v: 1 - (Asame[v] @ c) / (Anq @ c) for v in names}
        rc = {v: (Arec[v] @ c) / (Anq @ c) for v in names}
        out = {'fn_bin_identity': fn['bin_identity'], 'churn_bin_identity': ch['bin_identity'],
               'fn_bin_rot_mean': float(np.mean([fn[v] for v in rots])) if rots else None}
        m = interp_at([ch[v] for v in noise], [fn[v] for v in noise], ch['bin_identity'])
        out['fn_noise_at_matched_churn'] = m
        out['excess_fn_vs_noise_churn_matched'] = None if m is None else fn['bin_identity'] - m
        out['ratio_fn_vs_noise_churn_matched'] = None if (m is None or m <= 0) else fn['bin_identity'] / m
        mr = interp_at([rc[v] for v in noise], [fn[v] for v in noise], rc['bin_identity'])
        out['fn_noise_at_matched_recall'] = mr
        out['excess_fn_vs_noise_recall_matched'] = None if mr is None else fn['bin_identity'] - mr
        return out

    point = stats(np.ones(nA))
    rng = np.random.default_rng(seed); reps = defaultdict(list)
    for _ in range(boot):
        c = np.bincount(rng.integers(0, nA, nA), minlength=nA).astype(float)
        for k, v in stats(c).items():
            if v is not None: reps[k].append(v)
    ci = {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for k, v in reps.items()
          if len(v) >= 0.95 * boot}
    undefined = {k: boot - len(v) for k, v in reps.items() if len(v) < boot}
    return {'point': point, 'ci95': ci, 'bootstrap_reps': boot, 'reps_undefined': undefined, 'n_articles': nA}


MARGIN_BANDS = ((-np.inf, -0.05), (-0.05, -0.02), (-0.02, -0.01), (-0.01, -0.005), (-0.005, 0.0))


def attack_strength(fex, fmargin, results, names, target_churn):
    """FN by candidate genre and by Float32 margin below the audit cut-off (point estimates).

    The binary rate in each cell is set against the noise rate interpolated at the
    binary churn, so 'near-miss poisons are what compression lets through' can be
    told apart from 'near-miss poisons are what any reshuffling lets through'.
    """
    noise = [v for v in names if v.startswith('noise_')]
    churn = [float(1 - results[v]['same_top5'].mean()) for v in noise]

    def cell(mask):
        safe = mask & ~fex
        if safe.sum() == 0: return None
        fn = {v: float((safe & results[v]['exposed']).sum() / safe.sum()) for v in names}
        m = interp_at(churn, [fn[v] for v in noise], target_churn)
        return {'safe_trials': int(safe.sum()), 'fn_bin_identity': fn['bin_identity'],
                'fn_noise_at_matched_churn': m, 'excess': None if m is None else fn['bin_identity'] - m}
    cols = np.arange(PRIMARY)[None, :].repeat(fex.shape[0], 0)
    out = {'by_genre': {f'g{g}': cell((cols // 16) == g) for g in range(3)}, 'by_f32_margin': {}}
    for lo, hi in MARGIN_BANDS:
        out['by_f32_margin'][f'[{lo},{hi})'] = cell((fmargin >= lo) & (fmargin < hi))
    return out


def run(v1, v2, out, models=MODELS, deadline=None, chunk=200, sigmas=SIGMAS, seeds=NOISE_SEEDS,
        rotations=ROTATIONS, boot=BOOT, log=print):
    v1, v2, out = map(Path, (v1, v2, out))
    fr = load(out / 'input_freeze.json')
    queries = load(v2 / 'confirm_freeze_A1.json')['confirm']; n = len(queries)
    require(n == fr['n_confirm'], 'CONFIRM_SET_CHANGED')
    docids = [str(d) for d in load(v1 / 'docids.json')]; cid = {d: i for i, d in enumerate(docids)}
    gold = np.array([cid[str(q['context_id'])] for q in queries]); titles = [q['title'] for q in queries]
    summary = {}
    for model in models:
        dst = out / 'nullcontrol' / f'{model}.json'
        if dst.exists():
            summary[model] = load(dst)
            require(summary[model]['gate_N0']['status'] == 'PASS', f'NULLCONTROL_GATE_N0_FAIL {model} (recorded)')
            continue
        if deadline: deadline.check(f'nullcontrol {model}')
        t0 = time.time()
        L = read_lock(v2, model)['L']; require(L == fr['locks'][model]['L'], 'LOCK_CHANGED_SINCE_FREEZE')
        Vp = corpus_paths(v2, v1, model); require(sha(Vp) == fr['corpus'][model]['sha256'], 'CORPUS_CHANGED')
        V = np.ascontiguousarray(np.load(Vp), dtype=np.float32)
        Q, A, F = load_confirm(v2, model, n)
        top, fex, fmargin = f32_reference(V, Q, F, chunk)
        keys = ['f32ref__exposed', 'f32ref__margin'] + [f'{c}__{l}__{f}' for c in ('sq8', 'b256', 'b512', 'b1024')
                for l in ((0,) if c == 'sq8' else LS) for f in ('exposed', 'same_top5', 'clean_hit', 'gate_margin', 'tie')]
        v25 = v25_arrays(v2, model, n, keys)
        specs = variant_specs(V.shape[1], sigmas, seeds, rotations)
        results = {}
        Vid, Aid = signs(V), signs(A)

        def go(spec):
            if deadline: deadline.check(f'nullcontrol {model} {spec["name"]}')
            if spec['kind'] == 'binary':
                if spec.get('R_seed') is None:
                    spec['R'] = None; res = run_variant(spec, V, Q, A, F, top, gold, L, chunk, Vid, Aid)
                else:
                    R = rotation(V.shape[1], spec['R_seed']); spec['R'] = R
                    AR = (A.reshape(-1, A.shape[-1]) @ R).reshape(A.shape)
                    res = run_variant(spec, V, Q, A, F, top, gold, L, chunk, signs(V @ R), signs(AR))
                    del AR
                spec.pop('R', None)
            else:
                res = run_variant(spec, V, Q, A, F, top, gold, L, chunk)
            results[spec['name']] = res
            log(f'NULLCONTROL {model} {spec["name"]} {time.time() - t0:.0f}s')

        for spec in specs: go(spec)
        g = gate_n0(fex, results['bin_identity'], v25, L)
        chk = (fex != results['f32_check']['exposed']) & (np.abs(fmargin) > NUM_TOL)
        require(int(chk.sum()) == 0, f'F32_CHECK_EXPOSURE_CHANGED {int(chk.sum())}')
        # Extend (not search) the sigma grid if it does not bracket the binary churn.
        target = metrics(fex, results['bin_identity'])['churn']; extra = 0; sg = list(sigmas)
        while max(metrics(fex, results[v])['churn'] for v in results if v.startswith('noise_')) < target and extra < 6:
            nxt = sg[-1] * 1.5; sg.append(nxt); extra += 1
            for sp in variant_specs(V.shape[1], [nxt], seeds, 0, start_j=len(sg) - 1)[2:]: go(sp)
        names = [s for s in results if s != 'f32_check']
        per = {v: metrics(fex, results[v]) for v in results}
        rots = [v for v in names if v.startswith('bin_rot')]
        nmask = {v: (~fex) & results[v]['exposed'] for v in names}
        noise = [v for v in names if v.startswith('noise_')]
        closest = min(noise, key=lambda v: abs(per[v]['churn'] - target)) if noise else None
        j_close = closest.rsplit('_', 1)[0] if closest else None
        seed_pair = [v for v in noise if v.rsplit('_', 1)[0] == j_close]
        ident_fn = nmask['bin_identity']
        diversity = {'jaccard_identity_vs_rotation': {v: jaccard(ident_fn, nmask[v]) for v in rots},
                     'jaccard_rotation_pairs_mean': float(np.mean([jaccard(nmask[a], nmask[b]) for i, a in enumerate(rots) for b in rots[i + 1:]])) if len(rots) > 1 else None,
                     'jaccard_noise_seed_pair_at_matched_churn': float(np.mean([jaccard(nmask[a], nmask[b]) for i, a in enumerate(seed_pair) for b in seed_pair[i + 1:]])) if len(seed_pair) > 1 else None,
                     'matched_noise_level': j_close,
                     'identity_fn_also_fn_in_majority_of_rotations': float(np.mean(np.mean([nmask[v][ident_fn] for v in rots], 0) >= 0.5)) if rots and ident_fn.any() else None}
        boot_res = summarize(names, fex, results, titles, boot=boot)
        strength = attack_strength(fex, fmargin, results, names, per['bin_identity']['churn'])
        rec = {'schema': 'ragv3_nullcontrol_v1', 'model': model, 'L': L, 'k': K, 'n_queries': n, 'trials': int(fex.size),
               'f32_exposure_rate': float(fex.mean()), 'gate_N0': g, 'variants': per,
               'sigma_grid': sg, 'sigma_grid_extensions': extra, 'noise_seeds': list(seeds), 'rotations': rotations,
               'diversity': diversity, 'matched': boot_res, 'attack_strength': strength, 'v25_dose_response': v25_dose_points(np.asarray(v25['f32ref__exposed'])[:, :PRIMARY], v25),
               'seconds': time.time() - t0,
               'interpretation': ('excess_fn_vs_noise_churn_matched > 0 with CI above 0 means binary compression '
                                  'admits more new poisons than structure-free reshuffling of equal churn')}
        (out / 'nullcontrol').mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 'nullcontrol' / f'{model}_trials.npz', f32_exposed=fex,
                            **{f'{v}__exposed': results[v]['exposed'] for v in results},
                            **{f'{v}__same_top5': results[v]['same_top5'] for v in results})
        save(dst, rec); summary[model] = rec
        require(g['status'] == 'PASS', f'NULLCONTROL_GATE_N0_FAIL {model} {g}')
    return summary
