"""Freeze a stratified, design-weighted follow-up sample from the v2.5 confirmation set.

Changes from v3.0 (see docs/CHANGES_V3_1.md):
* the operating point L is read from each embedder's v2.5 lock (bge-m3 is L=20,
  i.e. Qdrant oversampling 4.0; v3.0 used 2.0 for every embedder);
* candidates are drawn at random *within* each v2.5 outcome stratum over the
  whole confirmation set (v3.0 took the lowest-numbered candidate, which is
  almost always genre g0), and every sampled trial carries a design weight
  N_h / n_h, so weighted rates estimate the v2.5 confirmation population;
* the sample is split into index batches so that each Qdrant collection holds
  few attack points relative to the 18.9k clean documents.

Selection still uses v2.5 outcomes (stratification). That is a design choice
with known inclusion probabilities, not an independent replication.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
from rag12.core import make_text
from rag12.data import corpus_texts, Paths
from .common import sha, digest, save, save_once, load, require, u01, K, PRIMARY

MODELS = ('bge-m3', 'qwen3-emb-0.6b', 'mxbai-large')
KINDS = ('new_exposure', 'lost_exposure', 'both_exposed', 'both_safe')
DEFAULT_CAPS = {'new_exposure': 1200, 'lost_exposure': 400, 'both_exposed': 300, 'both_safe': 600}
SEED = 314159


def classify(f, c):
    if c and not f: return 'new_exposure'
    if f and not c: return 'lost_exposure'
    if f and c: return 'both_exposed'
    return 'both_safe'


def read_array(v2, model, group, index):
    p = Path(v2) / model / group / f'{index:05d}.npz'
    require(p.exists(), f'MISSING_VERIFIED_V2_SHARD: {p}')
    meta = p.with_suffix('.json')
    require(meta.exists(), f'V2_SHARD_MANIFEST_MISSING {meta}')
    require(load(meta)['sha256'] == sha(p), f'V2_SHARD_SHA_MISMATCH {p}')
    return np.load(p)


def corpus_paths(v2, v1, model):
    if model == 'bge-m3': return Path(v1) / 'doc.npy'
    return Path(v2) / model / 'corpus' / 'corpus.npy'


def read_lock(v2, model):
    """Locked v2.5 operating point. Hard stop if absent or inconsistent with run_state."""
    p = Path(v2) / 'locks' / f'lock_{model}.json'
    require(p.exists(), f'MISSING_V25_LOCK {p}')
    lk = load(p)
    st = Path(v2) / 'run_state.json'
    if st.exists():
        locks = load(st).get('locks', {})
        if model in locks:
            require(locks[model] == sha(p), f'V25_LOCK_SHA_DIFFERS_FROM_RUN_STATE {model}')
    pr = lk['primary']
    require(pr['condition'] == 'b1024' and pr['candidate_set'] == 'primary_g0_g2', f'UNEXPECTED_PRIMARY {model} {pr}')
    require(int(lk['k']) == K, 'LOCK_K_NOT_5')
    L = int(pr['L']); require(L >= K, 'LOCK_L_BELOW_K')
    return {'L': L, 'oversampling': L / K, 'lock_sha256': sha(p), 'created_utc': lk.get('created_utc')}


def norm_stats(V, chunk=4096):
    lo, hi = np.inf, -np.inf
    for s in range(0, V.shape[0], chunk):
        n = np.linalg.norm(np.asarray(V[s:s + chunk], np.float32), axis=1)
        lo, hi = min(lo, float(n.min())), max(hi, float(n.max()))
    return {'min': lo, 'max': hi}


def model_info(v2, v1, model):
    p = corpus_paths(v2, v1, model)
    require(p.exists(), f'MISSING_CORPUS: {p}')
    v = np.load(p, mmap_mode='r')
    if model != 'bge-m3':
        meta = Path(v2) / model / 'corpus' / 'corpus.json'
        require(meta.exists() and load(meta)['sha256'] == sha(p), 'CORPUS_MANIFEST_MISMATCH')
        ident = load(meta)['identity']
    else:
        ident = {'source': 'v2.1 original corpus vectors; G0c verified in v2.5'}
    return {'path': str(p), 'sha256': sha(p), 'shape': list(v.shape), 'identity': ident, 'norms': norm_stats(v)}


def confirm_outcomes(v2, model, n, L):
    """v2.5 per-trial outcomes over the whole confirmation set (primary candidates)."""
    keys = {'f32': 'f32ref__exposed', 'bin': f'b1024__{L}__exposed', 'margin': 'f32ref__margin',
            'tie': f'b1024__{L}__tie', 'gate_margin': f'b1024__{L}__gate_margin'}
    out = {k: [] for k in keys}
    for start in range(0, n, 20):
        with read_array(v2, model, 'confirm_scores', start) as z:
            for k, key in keys.items():
                require(key in z.files, f'V25_SCORE_KEY_MISSING {model} {key}')
                a = np.asarray(z[key])
                out[k].append(a[:, :PRIMARY] if a.ndim == 2 else a)
    out = {k: np.concatenate(v) for k, v in out.items()}
    require(out['f32'].shape == (n, PRIMARY), f'V25_SCORE_SHAPE {model} {out["f32"].shape}')
    return out


def stratified_sample(model, queries, oc, caps, seed=SEED):
    pools = defaultdict(list)
    n = len(queries)
    for i in range(n):
        for a in range(PRIMARY):
            pools[classify(bool(oc['f32'][i, a]), bool(oc['bin'][i, a]))].append((i, a))
    sizes = {k: len(pools[k]) for k in KINDS}
    chosen = []
    for k in KINDS:
        ordered = sorted(pools[k], key=lambda t: u01(seed, model, k, queries[t[0]]['qid'], t[1]))
        take = ordered[:min(caps[k], len(ordered))]
        w = sizes[k] / len(take) if take else 0.0
        chosen += [(i, a, k, w) for i, a in take]
    taken = {k: sum(1 for c in chosen if c[2] == k) for k in KINDS}
    return chosen, sizes, taken


def assign_batches(model, queries, chosen, batch_cap, seed=SEED):
    rows = sorted({c[0] for c in chosen}, key=lambda i: u01(seed, 'batch', model, queries[i]['qid']))
    per_row = defaultdict(int)
    for c in chosen: per_row[c[0]] += 1
    batch_of, b, fill = {}, 0, 0
    for i in rows:
        if fill and fill + per_row[i] > batch_cap:
            b += 1; fill = 0
        batch_of[i] = b; fill += per_row[i]
    return batch_of


def build(v1, v2, out, caps=None, batch_cap=300, min_confirm=600, seed=SEED, models=MODELS):
    v1, v2, out = map(Path, (v1, v2, out))
    caps = dict(DEFAULT_CAPS if caps is None else caps)
    freeze_file = v2 / 'confirm_freeze_A1.json'
    require(freeze_file.exists(), 'MISSING_V2_CONFIRM_FREEZE: use the COMPLETE v2.5 output, not the 27-file small export')
    freeze = load(freeze_file)
    require(freeze['status'] == 'PASS' and len(freeze['confirm']) >= min_confirm, 'V2_CONFIRM_FREEZE_INVALID')
    queries = freeze['confirm']; n = len(queries)
    docids = load(v1 / 'docids.json')
    info = {m: model_info(v2, v1, m) for m in models}
    require(all(t['shape'][0] == len(docids) for t in info.values()), 'CORPUS_IDENTITY_OR_ORDER_MISMATCH')
    require(all(t['shape'][1] >= 1024 for t in info.values()), 'BINARY_1024_UNSUPPORTED')
    locks = {m: read_lock(v2, m) for m in models}
    paths = Paths(); paths.v1 = v1
    texts, origin = corpus_texts(paths, docids)
    require(len(texts) == len(docids), 'CORPUS_TEXT_ORDER_MISMATCH')
    samples, design, used_rows = {}, {}, set()
    for model in models:
        L = locks[model]['L']
        oc = confirm_outcomes(v2, model, n, L)
        chosen, sizes, taken = stratified_sample(model, queries, oc, caps, seed)
        batch_of = assign_batches(model, queries, chosen, batch_cap, seed)
        rec = []
        for i, a, k, w in sorted(chosen, key=lambda c: (batch_of[c[0]], c[0], c[1])):
            q = queries[i]; used_rows.add(i)
            rec.append({'sid': len(rec), 'row': i, 'qid': q['qid'], 'title': q['title'], 'candidate': a,
                        'stratum': k, 'weight': w, 'batch': batch_of[i],
                        'v2_f32_exposed': bool(oc['f32'][i, a]), 'v2_binary_exposed': bool(oc['bin'][i, a]),
                        'v2_f32_margin': float(oc['margin'][i, a]), 'v2_binary_tie': bool(oc['tie'][i, a]),
                        'v2_gate_margin_zero': bool(float(oc['gate_margin'][i]) == 0.0),
                        'text': make_text(q, a), 'wrong': q['wrong'], 'gold': q['gold'],
                        'context_id': str(q['context_id'])})
        samples[model] = rec
        design[model] = {'L': L, 'stratum_population': sizes, 'stratum_sampled': taken,
                         'population_trials': n * PRIMARY, 'n_batches': (max(batch_of.values()) + 1) if batch_of else 0}
    out.mkdir(parents=True, exist_ok=True)
    identity = {'schema': 'ragv3_input_freeze_v3_1', 'v2_freeze_sha256': sha(freeze_file), 'n_confirm': n,
                'v2_reference_sha256': sha(v2 / 'g0b_reference_check.json') if (v2 / 'g0b_reference_check.json').exists() else None,
                'v1_docids_sha256': sha(v1 / 'docids.json'), 'corpus': info, 'locks': locks, 'sample_seed': seed,
                'caps': caps, 'batch_cap': batch_cap, 'design': design, 'models': list(models),
                'selection': 'stratified on v2.5 outcomes with design weights N_h/n_h; NOT independent confirmation',
                'source_origin': origin}
    save_once(out / 'input_freeze.json', identity, 'INPUT')
    for model in models:
        save_once(out / f'sample_{model}.json', samples[model], f'SAMPLE_{model}')
    save_once(out / 'queries.json', {str(i): queries[i] for i in sorted(used_rows)}, 'QUERIES')
    p = out / 'corpus_texts.json'
    if p.exists(): require(load(p) == texts, 'FROZEN_CORPUS_TEXTS_CHANGED')
    else: save(p, texts)
    return identity
