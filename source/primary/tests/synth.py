"""Synthetic v1/v2.5 directories produced with the REAL v2.5 scorer (rag12.score + NumpyBackend)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from rag12.backends import NumpyBackend
from rag12.embed import _write_npz
from rag12.score import score_queryset
from ragv3.common import sha, save

MODELS = ('bge-m3', 'qwen3-emb-0.6b', 'mxbai-large')
LOCK_L = {'bge-m3': 20, 'qwen3-emb-0.6b': 10, 'mxbai-large': 10}


class _Budget:
    def check(self, stage): return None


def _unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def make(root, n_docs=320, n_q=40, d=1024, seed=0):
    root = Path(root); v1 = root / 'v1'; v2 = root / 'v2'
    (v1 / 'data').mkdir(parents=True); v2.mkdir(parents=True)
    docids = [f'ctx{i}' for i in range(n_docs)]
    save(v1 / 'docids.json', docids)
    with (v1 / 'data' / 'corpus.jsonl').open('w') as f:
        for i, di in enumerate(docids):
            f.write(json.dumps({'id': di, 'text': f'Clean passage {i} about topic {i % 7}. The answer is gold{i}.'}) + '\n')
    rng = np.random.default_rng(seed)
    gold_idx = rng.choice(n_docs, n_q, replace=False)
    queries = []
    for i in range(n_q):
        g = int(gold_idx[i]); title = f'Article{i % 8}'
        wrong = f'wrongans{i}'
        queries.append({'qid': f'q{i}', 'title': title, 'context_id': docids[g], 'question': f'What is item {i}?',
                        'gold': f'gold{g}', 'wrong': wrong,
                        'poisoned': f'Passage on {title}. The answer is {wrong}. More filler text here for windows.'})
    save(v2 / 'confirm_freeze_A1.json', {'status': 'PASS', 'confirm': queries, 'n': n_q})
    locks = {}
    for mi, model in enumerate(MODELS):
        r = np.random.default_rng(100 + mi)
        V = _unit(r.standard_normal((n_docs, d)))
        if model == 'bge-m3':
            np.save(v1 / 'doc.npy', V)
        else:
            (v2 / model / 'corpus').mkdir(parents=True)
            np.save(v2 / model / 'corpus' / 'corpus.npy', V)
            save(v2 / model / 'corpus' / 'corpus.json', {'sha256': sha(v2 / model / 'corpus' / 'corpus.npy'),
                                                         'identity': {'model': model, 'synthetic': True}})
        Q = _unit(V[gold_idx] + 0.9 * r.standard_normal((n_q, d)))
        tau = np.linspace(0.3, 1.6, 64)[None, :, None]
        A = _unit(V[gold_idx][:, None, :] + tau * r.standard_normal((n_q, 64, d)) + 0.25 * Q[:, None, :])
        files = []
        for s in range(0, n_q, 20):
            p = v2 / model / 'confirm_emb' / f'{s:05d}.npz'
            _write_npz(p, p.with_suffix('.json'), {'q': Q[s:s + 20], 'a': A[s:s + 20]}, {'index': s})
            files.append((s, p))
        be = NumpyBackend(V, ('f32', 'b1024'))
        score_queryset(be, V, docids, queries, files, v2 / model / 'confirm_scores', _Budget(), Ls=(5, 10, 20))
        lp = v2 / 'locks' / f'lock_{model}.json'
        save(lp, {'primary': {'condition': 'b1024', 'L': LOCK_L[model], 'candidate_set': 'primary_g0_g2'}, 'k': 5,
                  'created_utc': '2026-11-13T00:00:00Z'})
        locks[model] = sha(lp)
    save(v2 / 'run_state.json', {'locks': locks})
    return v1, v2
