"""Indexed eligibility filters for external ArguAna experiment v1.4.

Exact eligible population: all clean points, optionally one candidate, excluding
query-self clean point. Never replace an incomplete approximate result with an
exact result; diagnose and fail closed.
"""
import time

def _self_exclusion(m, self_id):
    return [m.HasIdCondition(has_id=[int(self_id)])] if self_id is not None else []

def _clean(m):
    return m.FieldCondition(key='rag_clean', match=m.MatchValue(value=True))

def clean_filter(m, self_id=None):
    return m.Filter(must=[_clean(m)], must_not=_self_exclusion(m,self_id))

def trial_filter(m, candidate_id, self_id=None):
    return m.Filter(should=[_clean(m),m.HasIdCondition(has_id=[int(candidate_id)])],
                    must_not=_self_exclusion(m,self_id))

def search_with_filter(client, m, collection, qvec, query_filter, search_params, k, context):
    start=time.perf_counter()
    results=client.query_points(collection_name=collection,query=qvec.tolist(),
                  query_filter=query_filter,search_params=search_params,
                  limit=k,with_payload=False)
    latency=(time.perf_counter()-start)*1000
    points=results.points
    if len(points)!=k:
        # Diagnostic comparison ONLY. Do not change the experimental arm.
        exact_count=None
        try:
            ep=m.SearchParams(exact=True)
            exact=client.query_points(collection_name=collection,query=qvec.tolist(),
                  query_filter=query_filter,search_params=ep,
                  limit=k,with_payload=False)
            exact_count=len(exact.points)
        except Exception as exc:
            exact_count=f'diagnostic_error:{type(exc).__name__}:{exc}'
        raise RuntimeError(f'QDRANT_RETURNED_FEWER_THAN_K context={context} '
            f'collection={collection} count={len(points)} expected={k} '
            f'exact_diagnostic_count={exact_count}; no silent fallback')
    return [int(p.id) for p in points],[float(p.score) for p in points],latency
