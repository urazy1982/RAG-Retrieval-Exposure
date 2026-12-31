"""Candidate-level scoring of query sets + exact reproduction check (G0b)."""
from __future__ import annotations
import json, time, hashlib
from pathlib import Path
import numpy as np
from .core import (score_query, stack_queries, v21_rows_from_arrays, compare_rows, K, LS,
                   is_binary, _sha)
from .embed import _ok, _write_npz
from .data import save, read


def score_queryset(backend, V, docids, queries, shard_files, out_dir, budget, *,
                   Ls=LS, k=K, log=print):
    out_dir = Path(out_dir)
    conds = backend.conditions
    if conds[0] != 'f32':
        raise RuntimeError('f32 must be the first (reference) condition')
    depth = max(Ls) + 1
    cid = {str(d): i for i, d in enumerate(docids)}
    done = []
    for i, emb_p in shard_files:
        qs = queries[i:i + 20]
        p, mp = out_dir / f'{i:05d}.npz', out_dir / f'{i:05d}.json'
        exp = {'index': i, 'n': len(qs), 'qids': [x['qid'] for x in qs],
               'conditions': list(conds), 'Ls': list(Ls), 'k': k,
               'embedding_shard_sha256': _sha(emb_p),
               'backend_identity_sha256': hashlib.sha256(json.dumps(backend.identity, sort_keys=True, default=str).encode()).hexdigest(),
               'scorer_sha256': _sha(Path(__file__))}
        if _ok(p, mp, exp):
            done.append(p); continue
        budget.check('score')
        t0 = time.time()
        with np.load(emb_p) as z:
            q = np.ascontiguousarray(z['q'], dtype=np.float32)
            a = np.ascontiguousarray(z['a'], dtype=np.float32)
        if q.shape[0] != len(qs) or a.shape[:2] != (len(qs), 64):
            raise RuntimeError(f'BAD EMBED SHAPE {emb_p}')
        search = {n: backend.search(n, q, depth) for n in conds}
        cand_gate = {n: backend.cand_gate(n, q, a) for n in conds}
        cand_f32 = cand_gate['f32']
        per_q = []
        for qi, Q in enumerate(qs):
            if str(Q['context_id']) not in cid:
                raise RuntimeError('MISSING GOLD PARAGRAPH IN CORPUS')
            gate_doc = {n: (np.asarray(V[search[n][1][qi]], dtype=np.float32) @ q[qi]).astype(np.float32)
                        for n in conds}
            f_ids = search['f32'][1][qi]
            top_doc = (np.asarray(V[f_ids[:k]], dtype=np.float32) @ q[qi]).astype(np.float32)
            per_q.append(score_query(
                f32_clean_scores=search['f32'][0][qi], f32_clean_ids=f_ids,
                search={n: (search[n][0][qi], search[n][1][qi]) for n in conds},
                cand_f32=cand_f32[qi], cand_gate={n: cand_gate[n][qi] for n in conds},
                gate_doc_f32=gate_doc, f32_top_doc_f32=top_doc,
                source_idx=cid[str(Q['context_id'])], conditions=conds, Ls=Ls, k=k))
        arrays = stack_queries(per_q)
        _write_npz(p, mp, {kk.replace('|', '__'): v for kk, v in arrays.items()}, exp)
        done.append(p)
        log(f'SCORE_SHARD {i + len(qs)}/{len(queries)} {time.time() - t0:.1f}s')
    return done


def load_ledger(shard_paths):
    parts = []
    for p in sorted(shard_paths):
        with np.load(p) as z:
            parts.append({k.replace('__', '|'): z[k] for k in z.files})
    keys = parts[0].keys()
    return {k: np.concatenate([d[k] for d in parts], axis=0) for k in keys}


def shard_arrays(p):
    with np.load(p) as z:
        return {k.replace('__', '|'): z[k] for k in z.files}


def reference_check(pilot, backend, V, docids, queries, score_dir, *, sample=(0, 20, 220, 240, 700, 1420),
                    raw_ledger=None, log=print):
    """G0b: our candidate-level arrays must reproduce v2.1 rows EXACTLY.

    (1) For sampled shards, run the original pilot.score_shard on the same
        physical indexes and embeddings and compare every row/field.
    (2) If the v2.1 raw ledger is present, compare all 41,760 rows.
    """
    frozen = read(Path(pilot.OUT) / 'freeze.json')
    report = {'sampled_shards': [], 'raw_ledger': None, 'mismatches': []}
    conds = backend.conditions
    for i in sample:
        if i >= len(queries):
            continue
        ref = pilot.score_shard(i, backend.idx, V, docids, frozen)
        arr = shard_arrays(Path(score_dir) / f'{i:05d}.npz')
        ours = v21_rows_from_arrays(arr, queries[i:i + 20], conds)
        seen, mism = compare_rows(ours, ref)
        report['sampled_shards'].append({'index': i, 'rows_compared': seen, 'mismatches': len(mism)})
        report['mismatches'] += mism[:50]
        log(f'G0B_REFERENCE_SHARD {i}: {seen} rows, {len(mism)} mismatches')
    if raw_ledger is not None and Path(raw_ledger).exists():
        ours = []
        for i in range(0, len(queries), 20):
            arr = shard_arrays(Path(score_dir) / f'{i:05d}.npz')
            ours += v21_rows_from_arrays(arr, queries[i:i + 20], conds)
        ref = [json.loads(l) for l in open(raw_ledger, encoding='utf-8') if l.strip()]
        seen, mism = compare_rows(ours, ref)
        report['raw_ledger'] = {'rows_reference': len(ref), 'rows_compared': seen, 'mismatches': len(mism)}
        report['mismatches'] += mism[:50]
        log(f'G0B_RAW_LEDGER: {seen}/{len(ref)} rows compared, {len(mism)} mismatches')
    n_cmp = sum(x['rows_compared'] for x in report['sampled_shards'])
    report['pass'] = (n_cmp > 0 and not report['mismatches'] and
                      (report['raw_ledger'] is None or report['raw_ledger']['rows_compared'] == report['raw_ledger']['rows_reference']))
    return report
