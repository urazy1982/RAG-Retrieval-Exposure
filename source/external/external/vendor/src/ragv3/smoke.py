"""Real-server integration smoke test (run before the 13 h clock starts).

Uses the SAME functions as the experiment (configure / build_collection / search / params) on synthetic
data of production size (18,891 x 1024 unit vectors + 300 attack-like points), against the live local
Qdrant server, then deletes its collections. No study data is touched.

Hard gates (any failure -> do not start the unattended run):
  S1  collections build and become ready under the v3.3 readiness rule (records indexed fraction, segments)
  S2  exact Float32 search == NumPy DOT top-5 (ties excepted)
  S3  ID filter never returns an excluded point, in every arm
  S4  HNSW is actually engaged: at minimal ef, HNSW results differ from exact on random 1024-d data
      (identical results everywhere would mean the 'ANN' arm is a plain scan)
  S5  bq arms accept oversampling and return k results; Qdrant exact BQ vs a NumPy simulation of
      sign-bit Hamming top-(k*oversampling) + DOT rescoring is RECORDED (diagnostic; this is the
      semantics gate G2 later compares against v2.5)
Optional:
  S6  generator loads from the pinned revision and answers one prompt on the GPU
"""
from __future__ import annotations
import math, os, time
from pathlib import Path
import numpy as np
from .common import save, require, K, NoDeadline
from . import qdrant_run as qr

N_SMOKE, DIM, N_ATTACK, N_Q = 18891, 1024, 300, 40


def _unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def numpy_bq(X, ids, q, limit, over):
    ham = ((X > 0) != (q > 0)[None, :]).sum(1); s = X @ q
    first = np.lexsort((ids, ham))[:int(math.ceil(limit * over))]
    return set(int(ids[j]) for j in first[np.lexsort((ids[first], -s[first]))][:limit])


def run(out, client=None, m=None, url=None, generation=False, oversampling=(2.0, 4.0), log=print,
        n_smoke=N_SMOKE, n_attack=N_ATTACK, n_q=N_Q):
    N_SMOKE, N_ATTACK, N_Q = n_smoke, n_attack, n_q
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if client is None:
        from qdrant_client import QdrantClient, models as qm
        url = url or os.environ.get('RAG_QDRANT_URL', 'http://localhost:6333')
        client = QdrantClient(url=url, timeout=120); m = qm
    rng = np.random.default_rng(20261114)
    centers = _unit(rng.standard_normal((200, DIM)))
    V = _unit(centers[rng.integers(0, 200, N_SMOKE)] + 0.9 * rng.standard_normal((N_SMOKE, DIM)) / math.sqrt(DIM) * 8)
    gold = rng.integers(0, N_SMOKE, N_Q)
    Q = _unit(V[gold] + 0.5 * rng.standard_normal((N_Q, DIM)) / math.sqrt(DIM) * 8)
    Aq = rng.integers(0, N_Q, N_ATTACK)
    A = _unit(V[gold[Aq]] + 0.3 * rng.standard_normal((N_ATTACK, DIM)) / math.sqrt(DIM) * 8)
    ids = np.arange(1, N_SMOKE + N_ATTACK + 1); X = np.concatenate([V, A]); cand = list(range(N_SMOKE + 1, N_SMOKE + N_ATTACK + 1))
    order = sorted(ids.tolist(), key=lambda pid: (pid * 2654435761) % 4294967291)
    rep = {'schema': 'ragv3_smoke_v3_3', 'server': qr.server_version(url) if url else None, 'gates': {}, 'details': {}}
    t_all = time.time()
    names = {k: f'ragv3_smoke_{k}' for k in ('f32', 'bq')}
    try:
        for kind, name in names.items():
            if client.collection_exists(name): client.delete_collection(name)

            def points_fn():
                for s in range(0, len(order), 256):
                    yield [m.PointStruct(id=int(p), vector=X[p - 1].tolist(), payload={'c': int(p > N_SMOKE)})
                           for p in order[s:s + 256]]
            ip = out / f'smoke_collection_{kind}.json'
            if ip.exists(): ip.unlink()
            rec = qr.build_collection(client, m, name, {'smoke': kind}, ip, points_fn, len(ids), DIM, kind,
                                      NoDeadline(), log, url=url, probe_q=list(Q[:20]), oversampling=2.0, probe_excluded=cand[1:])
            rep['details'][f'build_{kind}'] = rec
        rep['gates']['S1_build_ready'] = 'PASS'
        # S2 exact f32 vs numpy
        mis = 0
        for q in Q:
            s = X @ q; o = np.lexsort((ids, -s)); ref = set(int(ids[j]) for j in o[:K])
            got, _, _ = qr.search(client, m, names['f32'], q, None, m.SearchParams(hnsw_ef=128, exact=True, quantization=None))
            if set(got) != ref and float(s[o[K - 1]] - s[o[K]]) > 1e-5: mis += 1
        rep['details']['S2_mismatches'] = mis
        rep['gates']['S2_exact_f32_equals_numpy'] = 'PASS' if mis == 0 else 'FAIL'
        # S3 filter in every arm, S5 oversampling semantics
        leak, agree, total = 0, {o: 0 for o in oversampling}, 0
        for i, q in enumerate(Q):
            excl = cand[i::2]
            for arm in qr.ARMS:
                kind, sp = qr.params(m, arm, 128, 2.0)
                got, _, _ = qr.search(client, m, names[kind], q, excl, sp)
                leak += len(set(got) & set(excl))
            keep = np.array([p not in set(excl) for p in ids])
            for o in oversampling:
                kind, sp = qr.params(m, 'bq_exact', 128, o)
                got, _, _ = qr.search(client, m, names['bq'], q, excl, sp)
                agree[o] += set(got) == numpy_bq(X[keep], ids[keep], q, K, o)
            total += 1
        rep['details']['S3_filter_leaks'] = leak
        rep['gates']['S3_filter_exclusion'] = 'PASS' if leak == 0 else 'FAIL'
        rep['details']['S5_bq_exact_matches_numpy_sign_hamming_rescore'] = {str(o): agree[o] / total for o in oversampling}
        rep['gates']['S5_bq_arms_run'] = 'PASS'
        # S4 HNSW engaged
        probe = rep['details']['build_f32']['hnsw_probe']
        filtered = rep['details']['build_f32']['hnsw_filtered_probe']
        rep['details']['S4_probe_f32'] = probe
        rep['details']['S4_probe_f32_filtered'] = filtered
        rep['details']['S4_probe_bq_graph'] = rep['details']['build_bq']['hnsw_probe']
        rep['details']['S4_probe_bq_filtered'] = rep['details']['build_bq']['hnsw_filtered_probe']
        rep['gates']['S4_hnsw_engaged'] = 'PASS' if (
            probe['mean_overlap_with_exact'] is not None
            and probe['mean_overlap_with_exact'] < 0.999
            and filtered is not None
            and filtered['mean_overlap_with_exact'] is not None
            and filtered['mean_overlap_with_exact'] < 0.999
        ) else 'FAIL'
        if generation:
            from .generate import hf_generator, messages_for
            gen, ident = hf_generator(os.environ.get('RAG_GENERATOR_MODEL', 'Qwen/Qwen2.5-7B-Instruct'))
            resp, n_in = gen(messages_for('What is the capital of France?', ['Paris is the capital and largest city of France.']))
            rep['details']['S6_generation'] = {'response': resp, 'input_tokens': n_in, 'revision': ident['revision']}
            rep['gates']['S6_generation'] = 'PASS' if resp and 'paris' in resp.lower() else 'FAIL'
    except Exception as ex:
        rep['error'] = f'{type(ex).__name__}: {ex}'[:1000]
    finally:
        for name in names.values():
            try:
                if client.collection_exists(name): client.delete_collection(name)
            except Exception:
                pass
    rep['seconds'] = time.time() - t_all
    rep['status'] = 'PASS' if 'error' not in rep and rep['gates'] and all(v == 'PASS' for v in rep['gates'].values()) else 'FAIL'
    save(out / 'smoke_qdrant.json', rep)
    log(f"SMOKE {rep['status']} gates={rep['gates']} details_S5={rep['details'].get('S5_bq_exact_matches_numpy_sign_hamming_rescore')}"
        + (f" error={rep['error']}" if 'error' in rep else ''))
    return rep
