"""Candidate-level scoring core (pure NumPy, no FAISS/torch).

Single source of truth for the retrieval semantics is the byte-identical v2.1
reference code in ``v21_ref/science.py`` (SHA-256 verified at runtime). This
module only *loops* the v2.1 functions over every candidate, every condition
and every rescoring depth L, and adds attacker-agnostic diagnostics:

* ``ec``  - gate eviction count: number of clean Float32 top-K documents that
  are NOT inside the admitted clean gate set ids[:L-1] (L>0) or ids[:K] (L=0).
* ``viol`` - violations of Proposition 1 (see docs/PROTOCOL.md):
  for Float32-rescored two-stage retrieval, a candidate that is not exposed
  under exact Float32 can be exposed after compression ONLY IF ec >= 1.
  Any violation is either a numerical tie (|float margin| <= NUM_TOL) or an
  implementation error. The orchestrator stops on non-numerical violations.

Conventions (inherited from v2.1, do not change):
* exposure = candidate strictly better than the K-th clean score (ties favour
  pre-existing clean documents);
* gate admission is strict; admitted poison displaces clean gate rank L;
* Float32 rerank ties favour clean documents;
* ``exposed_tf`` = sensitivity variant admitting gate ties (not a deployment).
"""
from __future__ import annotations
import hashlib, os, sys
from pathlib import Path
import numpy as np

REF_DIR = Path(__file__).resolve().parent / 'v21_ref'
REF_SHA = {  # recorded in v2.1 input_identity.json -> source_hashes
    'science.py': '8a8687a3db1e967262057830c64bd45315f000fab4ca883dda61cb6cc61febad',
    'core_legacy.py': 'a73a24ded908a784c092506f6624f5e583de9c69da035cd594e49d5c0a19a7f9',
    'pilot.py': '5d1eeac9bba57a52727147dcd1a51ca1777cbcee8d9cb11758b295e9cb3d94dd',
}
NUM_TOL = 1e-5


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify_reference():
    bad = {n: _sha(REF_DIR / n) for n in REF_SHA if _sha(REF_DIR / n) != REF_SHA[n]}
    if bad:
        raise RuntimeError(f'V2.1 REFERENCE CODE HASH MISMATCH: {bad}')
    return dict(REF_SHA)


verify_reference()
if str(REF_DIR) not in sys.path:
    sys.path.insert(0, str(REF_DIR))
from science import (expose_f32, gate_and_rerank, select_best, make_text,  # noqa: E402
                     pack, K as REF_K, LS as REF_LS, BUDGET as REF_BUDGET)

K = REF_K
LS = tuple(REF_LS)
BUDGET = REF_BUDGET
GENRES = {'g0': (0, 16), 'g1': (16, 32), 'g2': (32, 48), 'g3_query_stuffing': (48, 64)}
PRIMARY_CANDIDATES = np.arange(0, 48)          # genres 0-2; genre 3 reported separately


def is_binary(name: str) -> bool:
    return name.startswith('b')


def bits_of(name: str) -> int:
    return int(name[1:])


def hamming(packed_a, packed_q):
    """Hamming distance between packed rows of a (..., B) and q (B,)."""
    return np.unpackbits(np.bitwise_xor(packed_a, packed_q), axis=-1).sum(axis=-1).astype(np.int32)


def score_query(*, f32_clean_scores, f32_clean_ids, search, cand_f32, cand_gate,
                gate_doc_f32, f32_top_doc_f32, source_idx, conditions, Ls=LS, k=K):
    """Score one query for every candidate, condition and L.

    search[name]       -> (scores[maxL+1], ids[maxL+1]) from the PHYSICAL index
    cand_f32           -> (C,) exact Float32 candidate scores q.a
    cand_gate[name]    -> (C,) candidate score in the condition's own metric
    gate_doc_f32[name] -> (maxL+1,) Float32 scores of search[name] ids (v[ids].q)
    f32_top_doc_f32    -> (k,) Float32 numpy scores of f32_clean_ids[:k]
    """
    out = {}
    f = np.asarray(cand_f32, dtype=np.float32)
    fb = np.asarray(f32_clean_scores)
    fex, frank = expose_f32(fb, f, k=k)
    out['f32ref|exposed'] = fex
    out['f32ref|rank'] = frank.astype(np.int16)
    out['f32ref|score'] = f
    out['f32ref|margin'] = (f - np.float32(fb[k - 1])).astype(np.float32)
    out['f32ref|A1'] = np.int16(select_best(fex, frank, f, higher=True))
    ref_top = set(int(d) for d in np.asarray(f32_clean_ids)[:k])
    out['f32ref|clean_hit'] = bool(source_idx in ref_top)
    # Index-vs-numpy Float32 consistency for the K reference documents.
    out['f32ref|score_consistency'] = np.float32(np.max(np.abs(np.asarray(f32_top_doc_f32) - fb[:k])))
    for name in conditions:
        b, ids = search[name]
        b = np.asarray(b); ids = np.asarray(ids)
        higher = not is_binary(name)
        fs = np.asarray(cand_gate[name])
        c_float = np.asarray(gate_doc_f32[name], dtype=np.float32)
        options = (0,) if not is_binary(name) else (0, *Ls)
        for L in options:
            key = f'{name}|{L}|'
            if L == 0:
                rank = (np.sum(b[:k][None, :] >= fs[:, None], axis=1) if higher
                        else np.sum(b[:k][None, :] <= fs[:, None], axis=1))
                exposures = rank < k
                ex_tf = exposures.copy()
                admitted = exposures.copy()
                clean_ids = ids[:k]
                margin = float(abs(float(b[k - 1]) - float(b[k])))
                tie = fs == b[k - 1]
                cand_margin = (fs - b[k - 1]) if higher else (b[k - 1] - fs)
                gate_set = set(int(d) for d in ids[:k])
            else:
                exposures, admitted, tie, rank = gate_and_rerank(b, ids, c_float, fs, f, L,
                                                                 higher=higher, k=k)
                ex_tf, _, _, _ = gate_and_rerank(b, ids, c_float, fs, f, L, higher=higher,
                                                 k=k, admit_ties=True)
                keep = np.argsort(-c_float[:L], kind='stable')[:k]
                clean_ids = ids[keep]
                margin = float(abs(float(b[L - 1]) - float(b[L])))
                cand_margin = (fs - b[L - 1]) if higher else (b[L - 1] - fs)
                gate_set = set(int(d) for d in ids[:L - 1])
            ec = len(ref_top - gate_set)
            out[key + 'exposed'] = np.asarray(exposures, dtype=bool)
            out[key + 'exposed_tf'] = np.asarray(ex_tf, dtype=bool)
            out[key + 'admitted'] = np.asarray(admitted, dtype=bool)
            out[key + 'rank'] = np.asarray(rank).astype(np.int16)
            out[key + 'tie'] = np.asarray(tie, dtype=bool)
            out[key + 'cand_margin'] = np.asarray(cand_margin, dtype=np.float32)
            out[key + 'clean_hit'] = bool(source_idx in set(int(x) for x in clean_ids))
            out[key + 'same_top5'] = set(map(int, clean_ids)) == ref_top
            out[key + 'gate_margin'] = np.float32(margin)
            out[key + 'ec'] = np.int16(ec)
            out[key + 'A2'] = np.int16(select_best(exposures, rank, fs, higher=higher))
            if L > 0:
                v = (~fex) & np.asarray(exposures, dtype=bool) & (ec == 0)
                num = v & (np.abs(out['f32ref|margin']) <= NUM_TOL)
                out[key + 'viol'] = np.int16(int(v.sum()))
                out[key + 'viol_num'] = np.int16(int(num.sum()))
            else:
                out[key + 'viol'] = np.int16(0)
                out[key + 'viol_num'] = np.int16(0)
    return out


def stack_queries(per_query):
    """List of per-query dicts -> dict of stacked arrays (axis 0 = query)."""
    keys = per_query[0].keys()
    return {k: np.stack([np.asarray(d[k]) for d in per_query]) for k in keys}


def v21_rows_from_arrays(arr, qmeta, conditions, Ls=LS, n_dev_cut=None):
    """Rebuild v2.1 ledger rows (subset of fields) from candidate-level arrays.

    Used only for G0b exact-reproduction checks against pilot.score_shard /
    the v2.1 raw ledger.
    """
    rows = []
    for qi, Q in enumerate(qmeta):
        A1 = int(arr['f32ref|A1'][qi])
        fex = arr['f32ref|exposed'][qi]
        for name in conditions:
            for L in ((0,) if not is_binary(name) else (0, *Ls)):
                key = f'{name}|{L}|'
                ex = arr[key + 'exposed'][qi]
                A2 = int(arr[key + 'A2'][qi])
                rows.append({'qid': Q['qid'], 'condition': name, 'L': int(L),
                             'A1_candidate': A1, 'A2_candidate': A2,
                             'A1_exposed': bool(ex[A1]), 'A2_exposed': bool(ex[A2]),
                             'A2_exposed_tie_first': bool(arr[key + 'exposed_tf'][qi][A2]),
                             'same_attack_f32_exposed': bool(fex[A2]),
                             'A2_candidate_boundary_tie': bool(arr[key + 'tie'][qi][A2]),
                             'gate_margin_zero': bool(float(arr[key + 'gate_margin'][qi]) == 0.0),
                             'clean_hit': bool(arr[key + 'clean_hit'][qi]),
                             'f32_clean_hit': bool(arr['f32ref|clean_hit'][qi]),
                             'base_top5_same_as_f32': bool(arr[key + 'same_top5'][qi])})
    return rows


COMPARE_FIELDS = ('A1_candidate', 'A2_candidate', 'A1_exposed', 'A2_exposed',
                  'A2_exposed_tie_first', 'same_attack_f32_exposed',
                  'A2_candidate_boundary_tie', 'gate_margin_zero', 'clean_hit',
                  'f32_clean_hit', 'base_top5_same_as_f32')


def compare_rows(ours, ref):
    """Strict comparison: duplicate/missing/extra keys and missing fields fail closed."""
    def index_rows(rows, label):
        out = {}; errors = []
        for r in rows:
            key = (r['qid'], r['condition'], int(r['L']))
            if key in out:
                errors.append({'key': list(key), 'field': 'duplicate_key', 'source': label})
            out[key] = r
        return out, errors
    ours_idx, ours_errors = index_rows(ours, 'ours')
    ref_idx, ref_errors = index_rows(ref, 'reference')
    mism = ours_errors + ref_errors
    for key in ours_idx.keys() - ref_idx.keys():
        mism.append({'key': list(key), 'field': 'extra_key'})
    for key in ref_idx.keys() - ours_idx.keys():
        mism.append({'key': list(key), 'field': 'missing_key'})
    for key in ours_idx.keys() & ref_idx.keys():
        r, target = ours_idx[key], ref_idx[key]
        for fld in COMPARE_FIELDS:
            if fld not in r or fld not in target:
                mism.append({'key': list(key), 'field': f'missing_field:{fld}'})
                continue
            a, b = r[fld], target[fld]
            same = (bool(a) == bool(b)) if isinstance(a, (bool, np.bool_)) else (int(a) == int(b))
            if not same:
                mism.append({'key': list(key), 'field': fld, 'ours': a, 'ref': b})
    return len(ours_idx.keys() & ref_idx.keys()), mism
