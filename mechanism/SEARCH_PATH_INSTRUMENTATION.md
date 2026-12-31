# Qdrant 1.15.5 search-path instrumentation

| Requested per-query internal measurement | Status |
| --- | --- |
| Visited graph nodes | NOT_AVAILABLE |
| Distance computations | NOT_AVAILABLE |
| Candidate-pruning counts | NOT_AVAILABLE |

The public Query Points interface exposes scored results, processing time, and optional hardware usage. The saved metrics and telemetry snapshots are process or collection observations. They do not expose a supported per-query graph trace in this build. Source references are the [v1.15 Query Points API](https://api.qdrant.tech/v-1-15-x/api-reference/search/query-points) and [v1.15.5 gRPC definitions](https://raw.githubusercontent.com/qdrant/qdrant/v1.15.5/lib/api/src/grpc/proto/points.proto).

The request used `exact=false` and `hnsw_ef=128`. Qdrant can choose a segment-level scan, including under filtering and segment-size thresholds. Index membership establishes that a point was present in an indexed segment. Per-query path selection remains unobserved.

The row ledgers preserve raw returned point IDs and scores, return count, top five, candidate appearance in the raw return, and one-based candidate rank in the evaluated top five. They also preserve client elapsed time and Float32 brute-force reference rank. Paired summaries provide the intersections of returned candidate sets and of evaluated top-five sets. Build manifests record the two-phase or pooled upload, segment index configuration, mapping fingerprints, quantization configuration, and readiness timing. The six-point A4 return is the public API result before the application post-filter.
