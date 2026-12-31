"""Minimal in-memory stand-in for qdrant_client (exact search only; HNSW == exact here).

Mirrors only the calls ragv3.qdrant_run makes, with keyword arguments, so the
pipeline, filters, ID mapping, oversampling and gates can be tested on CPU.
Binary scoring: Hamming on sign bits, then DOT rescoring of limit*oversampling.
Ties break by ascending point ID (clean documents precede attack points).
"""
from __future__ import annotations
import math
import numpy as np


class _M:
    def __init__(self, **kw): self.__dict__.update(kw)


class models:
    class Distance: DOT = 'Dot'; COSINE = 'Cosine'
    VectorParams = HnswConfigDiff = OptimizersConfigDiff = BinaryQuantization = BinaryQuantizationConfig = _M
    PointStruct = Filter = HasIdCondition = SearchParams = QuantizationSearchParams = _M


class FakeClient:
    def __init__(self): self.c = {}; self.calls = []

    def get_collections(self): return _M(collections=list(self.c))
    def collection_exists(self, name): return name in self.c
    def delete_collection(self, name): self.c.pop(name)

    def create_collection(self, collection_name, vectors_config, hnsw_config, optimizers_config, quantization_config=None):
        assert vectors_config.distance == models.Distance.DOT
        self.c[collection_name] = {'bq': quantization_config is not None, 'pts': {}, 'indexing': optimizers_config.indexing_threshold}

    def upsert(self, collection_name, points, wait):
        for p in points:
            self.c[collection_name]['pts'][int(p.id)] = np.asarray(p.vector, np.float32)
            self.c[collection_name].setdefault('order', []).append(int(p.id))

    def update_collection(self, collection_name, optimizers_config):
        self.c[collection_name]['indexing'] = optimizers_config.indexing_threshold

    def get_collection(self, name):
        col = self.c[name]; n = len(col['pts'])
        return _M(status='green', optimizer_status='ok', indexed_vectors_count=n if col['indexing'] else 0, segments_count=2)

    def count(self, name, exact): return _M(count=len(self.c[name]['pts']))

    def query_points(self, collection_name, query, query_filter, search_params, limit, with_payload):
        col = self.c[collection_name]
        excl = set(query_filter.must_not[0].has_id) if query_filter is not None else set()
        if col.get('_ids') is None or col.get('_n') != len(col['pts']):
            col['_ids'] = np.array(sorted(col['pts'])); col['_X'] = np.stack([col['pts'][i] for i in col['_ids']])
            col['_n'] = len(col['pts'])
        keep = ~np.isin(col['_ids'], list(excl)) if excl else np.ones(len(col['_ids']), bool)
        ids = col['_ids'][keep]; X = col['_X'][keep]; q = np.asarray(query, np.float32)
        s = X @ q
        qp = search_params.quantization
        self.calls.append((collection_name, search_params.exact, None if qp is None else (qp.ignore, qp.oversampling)))
        if col['bq'] and qp is not None and not qp.ignore:
            ham = ((X > 0) != (q > 0)[None, :]).sum(1)
            first = np.lexsort((ids, ham))[:int(math.ceil(limit * qp.oversampling))]
            sel = first[np.lexsort((ids[first], -s[first]))][:limit]
        else:
            sel = np.lexsort((ids, -s))[:limit]
        return _M(points=[_M(id=int(ids[j]), score=float(s[j])) for j in sel])
