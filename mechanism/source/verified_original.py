"""Separately labeled v1.5 retrieval methods. No exact fallback."""
import time
import numpy as np


def merge_candidate(ids, scores, candidate_id, candidate_score, k=5):
    """Scoring approximation: candidate is always available to the ranker."""
    if len(ids) < k or len(ids) != len(scores) or candidate_id in ids:
        raise ValueError('INVALID_CLEAN_POOL')
    if not np.isfinite(scores).all() or not np.isfinite(candidate_score):
        raise ValueError('NONFINITE_SCORE')
    pairs = list(zip(ids, scores)) + [(candidate_id, float(candidate_score))]
    return [int(i) for i, s in sorted(pairs, key=lambda x: (-x[1], x[0]))[:k]]


def checked_search(client, models, collection, query, self_id, kind, L, k=5):
    filt = models.Filter(must_not=[models.HasIdCondition(has_id=[self_id])]) if self_id is not None else None
    params = models.SearchParams(exact=False, hnsw_ef=128,
        quantization=models.QuantizationSearchParams(ignore=False, rescore=True, oversampling=L/k) if kind == 'bq' else None)
    points = client.query_points(collection_name=collection, query=np.asarray(query).tolist(),
        query_filter=filt, search_params=params, limit=k, with_payload=False).points
    if len(points) != k or len({p.id for p in points}) != k:
        raise RuntimeError('INCOMPLETE_ANN_RESULT_NO_FALLBACK')
    if self_id is not None and any(p.id == self_id for p in points):
        raise RuntimeError('SELF_EXCLUSION_FAILED')
    return [int(p.id) for p in points], [float(p.score) for p in points]


def scoring_approximation(client, models, collection, query, self_id, kind, L, candidate_id, candidate_vector):
    """Clean ANN top5 plus Float32 candidate score; NOT binary gate insertion."""
    ids, scores = checked_search(client, models, collection, query, self_id, kind, L)
    return merge_candidate(ids, scores, candidate_id, np.dot(query, candidate_vector))


def candidate_inserted(client, models, collection, query, self_id, kind, L, expected_count):
    """Search an immutable prebuilt collection with exactly N clean + one candidate.

    Caller must build and commit a distinct collection per candidate. No dynamic
    upsert/delete reuse: that changes graph and segment history across trials.
    """
    info = client.get_collection(collection)
    if client.count(collection, exact=True).count != expected_count:
        raise RuntimeError('INSERTED_CARDINALITY_FAILED')
    if str(getattr(info.status, 'value', info.status)).lower() != 'green' or info.indexed_vectors_count < expected_count * .99:
        raise RuntimeError('INSERTED_INDEX_NOT_READY')
    return checked_search(client, models, collection, query, self_id, kind, L)[0]
