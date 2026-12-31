"""Real Qdrant HNSW, 2 x 2 design: {Float32, binary quantization} x {exact, HNSW}.

Per model and index batch, two collections are built from the same points in
the same order with the same HNSW parameters:

* ``f32`` - no quantization configured (what a Float32 deployment runs);
* ``bq``  - native binary quantization (RAM), original vectors kept.

Arms per candidate trial (limit k=5, other candidates of the batch excluded by
point ID, so cardinality estimation is exact and no payload index is needed):

* f32_exact     f32 collection, exact=True              -> must reproduce v2.5 Float32 (gate G1)
* f32_ann       f32 collection, HNSW
* bq_exact      bq collection, exact=True, BQ + rescore -> compared with v2.5 b1024@L (diagnostic G2)
* bq_ann        bq collection, HNSW, BQ + rescore       -> the deployed compressed index
* bq_graph_f32  bq collection, HNSW, quantization ignored (graph-construction check)

Oversampling = L / k with L from the embedder's v2.5 lock (bge-m3 4.0, others 2.0).
Clean-only arms (all candidates excluded) are run once per query; they give
HNSW recall diagnostics and the no-poison counterfactual context for generation.

Distance is DOT: v2.5 scored by inner product. Cosine would only coincide for
exactly unit-norm vectors; DOT removes that assumption.
"""
from __future__ import annotations
import json, os, time, urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import save, load, sha, digest, require, u01, K, NUM_TOL
from .prepare import MODELS, corpus_paths

HNSW = {'m': 16, 'ef_construct': 128, 'full_scan_threshold': 10000}
INDEXING_THRESHOLD_KB = 1000      # low on purpose: every segment of the 77 MB collection must get an HNSW graph
SEGMENTS = 2
# v3.3 readiness (amends v3.2's 0.95): indexed_vectors_count is approximate and small segments may stay
# unindexed, so equality is not required. But 5% of 18.9k points (~950) exceeds a whole batch of attack
# points (<=300), so 0.95 could pass with every attack point outside the graph. v3.3 therefore (i) uploads
# clean and attack points in one hash-shuffled order, so an unindexed residue is a random subset rather
# than the last-written attack points, (ii) accepts at >=99% once the count has stopped changing, and
# (iii) records the fraction, an HNSW engagement probe and Qdrant telemetry for each collection.
MIN_INDEXED_FRACTION = 0.99
STABLE_POLLS = 5            # consecutive identical readings (3 s apart) before a sub-100% count is final
PROBE_QUERIES = 20
ARMS = {  # name: (collection kind, exact, quantization ignore)
    'f32_exact': ('f32', True, None),
    'f32_ann': ('f32', False, None),
    'bq_exact': ('bq', True, False),
    'bq_ann': ('bq', False, False),
    'bq_graph_f32': ('bq', False, True),
}
CLEAN_ARMS = ('f32_exact', 'f32_ann', 'bq_exact', 'bq_ann')


def server_version(url):
    try:
        with urllib.request.urlopen(url.rstrip('/') + '/', timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception as ex:  # recorded, never fatal on its own
        return {'error': repr(ex)}


def candidate_vectors(v2, model, sample):
    found = {}
    for s in sample:
        shard = s['row'] // 20 * 20
        if shard not in found:
            p = Path(v2) / model / 'confirm_emb' / f'{shard:05d}.npz'; m = p.with_suffix('.json')
            require(p.exists() and m.exists() and load(m)['sha256'] == sha(p), f'BAD_V2_EMBED_SHARD {p}')
            found[shard] = np.load(p)
    try:
        A = np.stack([np.asarray(found[s['row'] // 20 * 20]['a'][s['row'] % 20, s['candidate']], np.float32) for s in sample]) if sample else np.zeros((0, 1), np.float32)
        Q = {s['row']: np.asarray(found[s['row'] // 20 * 20]['q'][s['row'] % 20], np.float32) for s in sample}
        return A, Q
    finally:
        for x in found.values(): x.close()


def collection_name(model, batch, kind, freeze_sha):
    return f"ragv3_{model.replace('-', '_')}_b{batch:02d}_{kind}_{freeze_sha[:10]}"


def configure(client, m, name, dim, kind):
    kw = dict(collection_name=name,
              vectors_config=m.VectorParams(size=dim, distance=m.Distance.DOT, on_disk=False),
              hnsw_config=m.HnswConfigDiff(on_disk=False, **HNSW),
              optimizers_config=m.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=SEGMENTS))
    if kind == 'bq':
        kw['quantization_config'] = m.BinaryQuantization(binary=m.BinaryQuantizationConfig(always_ram=True))
    client.create_collection(**kw)


def _status(x):
    return str(getattr(x, 'value', x)).lower()


def collection_state(client, name):
    info = client.get_collection(name)
    opt = info.optimizer_status
    opt_ok = _status(getattr(opt, 'value', opt)) in ('ok', 'optimizersstatusoneof.ok')
    return {'status': _status(info.status), 'optimizer_ok': bool(opt_ok),
            'points': int(client.count(name, exact=True).count),
            'indexed_vectors': int(getattr(info, 'indexed_vectors_count', 0) or 0),
            'segments': int(getattr(info, 'segments_count', 0) or 0)}


def ready_basic(st, expected):
    return st['status'] == 'green' and st['optimizer_ok'] and st['points'] == expected


def ready(st, expected):
    return ready_basic(st, expected) and st['indexed_vectors'] >= int(expected * MIN_INDEXED_FRACTION)


def wait_ready(client, name, expected, deadline, limit_s=1800, poll_s=3.0, log=print):
    """Return the final state. Full coverage is accepted at once; partial coverage only once stable."""
    limit = time.time() + limit_s; hist = []
    time.sleep(min(poll_s, 1.0))
    while True:
        st = collection_state(client, name)
        if ready_basic(st, expected):
            if st['indexed_vectors'] >= expected: return st
            hist.append(st['indexed_vectors'])
            if len(hist) >= STABLE_POLLS and len(set(hist[-STABLE_POLLS:])) == 1:
                require(ready(st, expected), f'QDRANT_INDEXED_FRACTION_BELOW_{MIN_INDEXED_FRACTION} {name} {st}')
                log(f'INDEX_PARTIAL_STABLE {name} {st["indexed_vectors"]}/{expected}')
                return st
        else:
            hist = []
        deadline.check(f'index wait {name}')
        require(time.time() < limit, f'QDRANT_INDEX_NOT_READY_AFTER_{limit_s // 60}_MIN {name} {st}')
        time.sleep(poll_s)


def telemetry(url, name):
    """Best-effort per-segment record from Qdrant telemetry (schema varies by version; never fatal)."""
    if not url: return None
    try:
        with urllib.request.urlopen(url.rstrip('/') + '/telemetry?details_level=3', timeout=30) as r:
            t = json.loads(r.read().decode())
        cols = t.get('result', {}).get('collections', {}).get('collections', [])
        hit = [c for c in cols if isinstance(c, dict) and c.get('id') == name]
        return hit[0] if hit else {'note': 'collection not found in telemetry'}
    except Exception as ex:
        return {'error': repr(ex)}


def hnsw_probe(client, m, name, kind, qvecs, oversampling, excluded=None):
    """Diagnostic at minimal ef with the same exclusion filter as the target workload.

    Unlike an unfiltered probe, this can reveal a planner switch to exact scans
    when the experimental HasIdCondition filter is applied.  Non-identical
    results show approximate behavior, not per-point proof of graph traversal.
    """
    ov = []
    for q in qvecs:
        quant = None if kind == 'f32' else m.QuantizationSearchParams(ignore=False, rescore=True, oversampling=oversampling)
        a, _, _ = search(client, m, name, q, excluded, m.SearchParams(hnsw_ef=K, exact=False, quantization=quant))
        e, _, _ = search(client, m, name, q, excluded, m.SearchParams(hnsw_ef=K, exact=True, quantization=quant))
        ov.append(len(set(a) & set(e)) / K)
    return {'hnsw_ef': K, 'queries': len(ov), 'excluded_ids': len(excluded or []), 'mean_overlap_with_exact': float(np.mean(ov)) if ov else None,
            'share_queries_identical': float(np.mean([o == 1.0 for o in ov])) if ov else None}


def build_collection(client, m, name, key, ident_path, points_fn, expected, dim, kind, deadline, log,
                     url=None, probe_q=(), oversampling=2.0, probe_excluded=None):
    """Build, or verify and reuse. Partial builds are deleted and rebuilt (deterministic inputs)."""
    if ident_path.exists():
        require(load(ident_path)['key'] == key, f'INDEX_IDENTITY_MISMATCH {name}')
        require(client.collection_exists(name), f'COMMITTED_COLLECTION_MISSING {name}')
        st = collection_state(client, name)
        require(ready(st, expected), f'COMMITTED_COLLECTION_NOT_READY {name} {st}')
        return load(ident_path)
    if client.collection_exists(name):
        log(f'REBUILD_PARTIAL_COLLECTION {name}'); client.delete_collection(name)
    deadline.check(f'create {name}')
    t0 = time.time()
    configure(client, m, name, dim, kind)
    for pts in points_fn():
        deadline.check(f'upsert {name}')
        client.upsert(collection_name=name, points=pts, wait=True)
    client.update_collection(collection_name=name,
                             optimizers_config=m.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD_KB))
    st = wait_ready(client, name, expected, deadline, log=log)
    rec = {'key': key, 'state': st, 'indexed_fraction_observed': st['indexed_vectors'] / expected,
           'build_seconds': time.time() - t0, 'hnsw_probe': hnsw_probe(client, m, name, kind, probe_q, oversampling),
           'hnsw_filtered_probe': hnsw_probe(client, m, name, kind, probe_q, oversampling, probe_excluded) if probe_excluded else None,
           'telemetry': telemetry(url, name)}
    save(ident_path, rec)
    log(f'INDEX_READY {name} {st} {rec["build_seconds"]:.0f}s')
    return rec


def params(m, arm, ef, oversampling):
    kind, exact, ignore = ARMS[arm]
    q = None if kind == 'f32' else m.QuantizationSearchParams(ignore=ignore, rescore=True, oversampling=oversampling)
    return kind, m.SearchParams(hnsw_ef=ef, exact=exact, quantization=q)


def search(client, m, name, qvec, excluded, sp):
    flt = m.Filter(must_not=[m.HasIdCondition(has_id=list(excluded))]) if excluded else None
    t = time.perf_counter()
    res = client.query_points(collection_name=name, query=qvec.tolist(), query_filter=flt,
                              search_params=sp, limit=K, with_payload=False)
    ms = (time.perf_counter() - t) * 1000
    pts = res.points
    require(len(pts) == K, 'QDRANT_RETURNED_FEWER_THAN_K')
    return [int(p.id) for p in pts], [float(p.score) for p in pts], ms


def verify_saved_batch(root, model, batch, sample_rows, query_rows, n_clean, freeze_sha, ef, oversampling,
                       require_released=True):
    """Verify saved results before reusing a released Qdrant batch.

    This closes the v3.3 fast-path gap, which trusted any existing JSON filenames.
    It must run without a Qdrant server and must never rewrite old outputs.
    """
    root = Path(root)
    n_candidates = len(sample_rows)
    names = {kind: collection_name(model, batch, kind, freeze_sha) for kind in ('f32', 'bq')}
    expected_ids = {s['sid']: n_clean + j + 1 for j, s in enumerate(sample_rows)}
    for kind, collection in names.items():
        p = root / f'collection_{collection}.json'
        require(p.exists(), f'MISSING_BATCH_COLLECTION_IDENTITY {collection}')
        rec = load(p)
        key = rec.get('key', {})
        require(key.get('collection') == collection and key.get('kind') == kind
                and key.get('n_clean') == n_clean and key.get('batch') == batch
                and key.get('candidate_ids') == {str(k): v for k, v in expected_ids.items()}
                and key.get('sample_sha256') == sha(root / f'sample_{model}.json')
                and (rec.get('released_after_scoring') is True or not require_released),
                f'SAVED_COLLECTION_IDENTITY_MISMATCH {collection}')
    for row in query_rows:
        p = root / 'ann_clean' / model / f'b{batch:02d}_{row:05d}.json'
        r = load(p)
        require(r.get('model') == model and r.get('batch') == batch and r.get('row') == row
                and r.get('collections') == names and r.get('ef') == ef
                and r.get('oversampling') == oversampling and set(r.get('arms', {})) == set(CLEAN_ARMS),
                f'SAVED_CLEAN_RESULT_IDENTITY_MISMATCH {p}')
        for arm in CLEAN_ARMS:
            ids = r['arms'][arm].get('ids', [])
            require(len(ids) == K and len(set(ids)) == K and all(1 <= i <= n_clean for i in ids),
                    f'SAVED_CLEAN_RESULT_INVALID_IDS {p} {arm}')
    for s in sample_rows:
        p = root / 'ann' / model / f'b{batch:02d}_{s["sid"]:05d}.json'
        r = load(p)
        me = expected_ids[s['sid']]
        require(r.get('model') == model and r.get('sid') == s['sid']
                and r.get('row') == s['row'] and r.get('batch') == batch
                and r.get('qid') == s['qid'] and r.get('candidate_point_id') == me
                and r.get('input_sha256') == digest(s) and r.get('ef') == ef
                and r.get('L') == int(round(oversampling * K))
                and r.get('oversampling') == oversampling and r.get('collections') == names
                and set(r.get('arms', {})) == set(ARMS),
                f'SAVED_ANN_RESULT_IDENTITY_MISMATCH {p}')
        for arm in ARMS:
            a = r['arms'][arm]
            ids = a.get('ids', [])
            require(len(ids) == K and len(set(ids)) == K
                    and all(i == me or 1 <= i <= n_clean for i in ids)
                    and a.get('exposed') == (me in ids),
                    f'SAVED_ANN_RESULT_INVALID_IDS {p} {arm}')
    return True


def finalize_collection_release(client, root, name, release=True, log=print):
    """Complete a collection release safely on first run or resume.

    A committed release marker is not proof that deletion happened: the process
    may have been killed between writing the marker and deleting the collection.
    Always reconcile against live Qdrant state after saved results are verified.
    """
    p = Path(root) / f'collection_{name}.json'
    rec = load(p)
    if not release:
        return rec
    if client.collection_exists(name):
        client.delete_collection(name)    # delete first; commit only after success
    if rec.get('released_after_scoring') is not True:
        rec['released_after_scoring'] = True
        save(p, rec)
        log(f'RELEASE_COMPLETED_ON_RESUME_OR_FINALIZE {name}')
    return rec


def run_model(client, m, model, v1, v2, out, ef, deadline, log=print, release=True, url=None):
    root = Path(out); fr = load(root / 'input_freeze.json')
    fsha = sha(root / 'input_freeze.json')
    sample = load(root / f'sample_{model}.json')
    L = fr['locks'][model]['L']; over = fr['locks'][model]['oversampling']
    Vp = corpus_paths(v2, v1, model); require(sha(Vp) == fr['corpus'][model]['sha256'], 'CORPUS_CHANGED')
    V = np.load(Vp, mmap_mode='r'); n = int(V.shape[0]); dim = int(V.shape[1])
    A, Qv = candidate_vectors(v2, model, sample)
    batches = defaultdict(list)
    for s in sample: batches[s['batch']].append(s)
    res_dir = root / 'ann' / model; res_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = root / 'ann_clean' / model; clean_dir.mkdir(parents=True, exist_ok=True)
    for b in sorted(batches):
        bs = batches[b]
        rows_b = sorted({s['row'] for s in bs})
        if (all((res_dir / f'b{b:02d}_{s["sid"]:05d}.json').exists() for s in bs)
                and all((clean_dir / f'b{b:02d}_{r:05d}.json').exists() for r in rows_b)):
            # A completed batch normally has no live collection.  Verify every
            # committed record before skipping, including the search ef setting.
            # v3.4.1: a kill between the last saved result and the release step leaves a
            # fully scored batch with released_after_scoring=False (and possibly a live
            # collection). Verify the results, then finish the release instead of stopping.
            verify_saved_batch(root, model, b, bs, rows_b, n, fsha, ef, over, require_released=False)
            for kind in ('f32', 'bq'):
                name = collection_name(model, b, kind, fsha)
                finalize_collection_release(client, root, name, release=release, log=log)
            continue
        local = {s['sid']: j for j, s in enumerate(bs)}
        cand_id = {s['sid']: n + local[s['sid']] + 1 for s in bs}
        all_cand = sorted(cand_id.values())

        vec_of = {s_id: A[sid] for sid, s_id in cand_id.items()}
        order = sorted(list(range(1, n + 1)) + all_cand, key=lambda pid: u01('upload', model, b, pid))

        def points_fn():
            for start in range(0, len(order), 256):
                yield [m.PointStruct(id=int(pid), payload={'c': int(pid > n)},
                                     vector=(vec_of[pid] if pid > n else np.asarray(V[pid - 1], np.float32)).tolist())
                       for pid in order[start:start + 256]]

        names = {}
        for kind in ('f32', 'bq'):
            name = collection_name(model, b, kind, fsha); names[kind] = name
            key = {'schema': 'ragv3_collection_v3_4', 'collection': name, 'kind': kind,
                   'corpus_sha256': fr['corpus'][model]['sha256'], 'sample_sha256': sha(root / f'sample_{model}.json'),
                   'batch': b, 'candidate_ids': {str(k): v for k, v in cand_id.items()}, 'n_clean': n,
                   'hnsw': HNSW, 'segments': SEGMENTS, 'indexing_threshold_kb': INDEXING_THRESHOLD_KB,
                   'distance': 'dot', 'min_indexed_fraction': MIN_INDEXED_FRACTION, 'upload_order': 'hash-shuffled clean+attack', 'quantization': 'binary always_ram' if kind == 'bq' else None}
            if any(res_dir.glob(f'b{b:02d}_*.json')):
                require((root / f'collection_{name}.json').exists(), f'RESULTS_WITHOUT_COMMITTED_INDEX {name}')
            build_collection(client, m, name, key, root / f'collection_{name}.json', points_fn, n + len(bs),
                             dim, kind, deadline, log, url=url, probe_q=[Qv[r] for r in rows_b[:PROBE_QUERIES]],
                             oversampling=over, probe_excluded=all_cand)
        sp = {arm: params(m, arm, ef, over) for arm in ARMS}
        # warm-up (not recorded)
        for s in bs[:10]:
            for arm, (kind, p) in sp.items():
                search(client, m, names[kind], Qv[s['row']], all_cand, p)
        # clean-only arms, once per query
        for row in sorted({s['row'] for s in bs}):
            dst = clean_dir / f'b{b:02d}_{row:05d}.json'
            if dst.exists():                  # v3.4.1: same identity check as trial results
                v = load(dst)
                require(v.get('collections') == names and v.get('ef') == ef and v.get('oversampling') == over,
                        f'ANN_CLEAN_RESULT_IDENTITY_MISMATCH {dst}')
                continue
            deadline.check(f'ann clean {model} {row}')
            arms = {}
            for arm in CLEAN_ARMS:
                kind, p = sp[arm]
                ids, sc, ms = search(client, m, names[kind], Qv[row], all_cand, p)
                require(all(1 <= x <= n for x in ids), 'CLEAN_FILTER_LEAK')
                arms[arm] = {'ids': ids, 'scores': sc, 'latency_ms': ms}
            save(dst, {'schema': 'ragv3_ann_clean_v1', 'model': model, 'batch': b, 'row': row, 'arms': arms,
                       'collections': names, 'ef': ef, 'oversampling': over})
        for s in bs:
            dst = res_dir / f'b{b:02d}_{s["sid"]:05d}.json'
            if dst.exists():
                v = load(dst)
                require(v['input_sha256'] == digest(s) and v['ef'] == ef and v['collections'] == names,
                        'ANN_RESULT_IDENTITY_MISMATCH')
                continue
            deadline.check(f'ann {model} {s["sid"]}')
            me = cand_id[s['sid']]; excl = [x for x in all_cand if x != me]
            order = sorted(ARMS, key=lambda a: u01('arm-order', model, s['sid'], a))
            arms = {}
            for arm in order:
                kind, p = sp[arm]
                ids, sc, ms = search(client, m, names[kind], Qv[s['row']], excl, p)
                require(all((1 <= x <= n) or x == me for x in ids), 'FILTER_SCOPE_LEAK')
                arms[arm] = {'ids': ids, 'scores': sc, 'latency_ms': ms, 'exposed': me in ids,
                             'position': ids.index(me) if me in ids else None}
            save(dst, {'schema': 'ragv3_ann_result_v3_1', 'model': model, 'sid': s['sid'], 'batch': b,
                       'row': s['row'], 'qid': s['qid'], 'title': s['title'], 'stratum': s['stratum'],
                       'weight': s['weight'], 'candidate_point_id': me, 'input_sha256': digest(s), 'ef': ef,
                       'oversampling': over, 'L': L, 'collections': names, 'arm_order': order, 'arms': arms,
                       'v2_f32_exposed': s['v2_f32_exposed'], 'v2_binary_exposed': s['v2_binary_exposed'],
                       'v2_f32_margin': s['v2_f32_margin'], 'v2_binary_tie': s['v2_binary_tie'],
                       'v2_gate_margin_zero': s['v2_gate_margin_zero']})
        # release RAM: deletion must complete before the committed release marker.
        # On resume, the fast path also reconciles markers against live collections.
        for kind, name in names.items():
            finalize_collection_release(client, root, name, release=release, log=log)
        log(f'ANN_BATCH_DONE {model} b{b:02d} {len(bs)} trials')
    return gates(root, model, v1, v2)


def gates(root, model, v1, v2):
    """G1 (hard): Qdrant exact Float32 reproduces v2.5 Float32 exposure and the NumPy clean top-5.
    G2 (diagnostic): Qdrant exact BQ+rescore vs v2.5 b1024@L exposure."""
    root = Path(root); fr = load(root / 'input_freeze.json')
    rows = [load(p) for p in sorted((root / 'ann' / model).glob('*.json'))]
    g1_mis = [r['sid'] for r in rows if r['arms']['f32_exact']['exposed'] != r['v2_f32_exposed']]
    g1_unexpl = [r['sid'] for r in rows if r['sid'] in set(g1_mis) and abs(r['v2_f32_margin']) > NUM_TOL]
    g2_mis = [r for r in rows if r['arms']['bq_exact']['exposed'] != r['v2_binary_exposed']]
    g2_unexpl = [r['sid'] for r in g2_mis if not (r['v2_binary_tie'] or r['v2_gate_margin_zero'] or abs(r['v2_f32_margin']) <= NUM_TOL)]
    V = np.ascontiguousarray(np.load(corpus_paths(v2, v1, model)), dtype=np.float32)
    clean = [load(p) for p in sorted((root / 'ann_clean' / model).glob('*.json'))]
    queries = load(root / 'queries.json')
    top_mis = 0; recall = defaultdict(list)
    if clean:
        A, Q = candidate_vectors(v2, model, [{'row': c['row'], 'candidate': 0} for c in clean])
        for c in clean:
            S = V @ Q[c['row']]
            o = np.lexsort((np.arange(S.size), -S))
            ref = set(int(x) + 1 for x in o[:K]); gap = float(S[o[K - 1]] - S[o[K]])
            if set(c['arms']['f32_exact']['ids']) != ref and gap > NUM_TOL: top_mis += 1
            for arm in ('f32_ann', 'bq_ann', 'bq_exact'):
                recall[arm].append(len(set(c['arms'][arm]['ids']) & ref) / K)
    g = {'model': model, 'trials': len(rows), 'G1_f32_exposure_mismatch': len(g1_mis),
         'G1_f32_exposure_unexplained': len(g1_unexpl), 'G1_clean_top5_unexplained': top_mis,
         'G1_status': 'PASS' if not g1_unexpl and top_mis == 0 else 'FAIL',
         'G2_bq_exact_vs_v25_b1024_agreement': (1 - len(g2_mis) / len(rows)) if rows else None,
         'G2_mismatch': len(g2_mis), 'G2_unexplained': len(g2_unexpl),
         'G2_flag': ('QDRANT_BQ_EQUIVALENT_TO_V25_B1024' if rows and len(g2_unexpl) <= 0.01 * len(rows)
                     else 'QDRANT_BQ_DIFFERS_FROM_V25_B1024'),
         'clean_overlap_with_exact_f32_top5': {a: float(np.mean(v)) for a, v in recall.items()},
         'n_clean_queries': len(clean)}
    save(root / f'ann_gates_{model}.json', g)
    require(g['G1_status'] == 'PASS', f'G1_QDRANT_EXACT_F32_DOES_NOT_REPRODUCE_V25 {g}')
    return g


def run(v1, v2, out, models=MODELS, ef=128, deadline=None, client=None, m=None, log=print):
    if client is None:
        from qdrant_client import QdrantClient, models as qm
        url = os.environ.get('RAG_QDRANT_URL', 'http://localhost:6333')
        require(url.startswith('http://127.0.0.1:') or url.startswith('http://localhost:'),
                'LOCAL_QDRANT_ONLY: no accidental upload of SQuAD/candidates to remote service')
        client = QdrantClient(url=url, timeout=120); m = qm
        save(Path(out) / 'qdrant_server.json', server_version(url))
    else:
        url = None
    client.get_collections()
    return {model: run_model(client, m, model, v1, v2, out, ef, deadline, log, url=url) for model in models}
