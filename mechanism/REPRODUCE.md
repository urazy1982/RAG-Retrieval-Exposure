# Reproducibility

The archived release used the Ubuntu-RAG Python environment at
`/home/research/rag_full_4x2_audited_code/.venv/bin/python`, Qdrant client 1.15.1,
and the upstream Linux Qdrant 1.15.5 executable. The server's version and commit
equaled the saved v3 server identity. The native server replaced the unavailable
local Docker-backed endpoint. The original search logic ran over loopback gRPC.
Client latencies apply to this transport and host. See the [Qdrant 1.15.5 release](https://github.com/qdrant/qdrant/releases/tag/v1.15.5).

The experiment uses the local v3.4.2 source tree, the ArguAna v1.5–v1.7 source tree,
the historical BGE-M3 v3 results and v2.5 embedding shards. The manifest records
input paths and hashes. The ZIP includes evidence and source snapshots. The
frozen embedding matrices and Qdrant storage are external inputs and outputs.
Retained scratch paths appear in the resource audit. No embedding generation is performed.

The mechanism CPU tests require the historical ArguAna v1.5 retrieval methods, the v1.7 construction and accounting modules, the external validation module and the v3.4.2 retrieval sources. The paired-outcome verifier (`scripts/check_m1_m2.py`) runs separately without these runtime dependencies.

Run the CPU tests first:

```bash
PY=/home/research/rag_full_4x2_audited_code/.venv/bin/python
PYTHONDONTWRITEBYTECODE=1 "$PY" test_cpu.py
```

For a new reproduction, use a fresh writable output folder on the validated
Windows evidence mount and fresh ext4 scratch. Use unused loopback ports. Download
the release archive onto ext4, extract the executable as `qdrant` into the scratch parent, and compare both SHA-256
digests with the freeze. Copy the scripts and source snapshots into the new evidence folder if that reproduction will produce its own ZIP.

```bash
PYTHONDONTWRITEBYTECODE=1 "$PY" run_experiments.py \
  --qdrant /tmp/fresh-mechanism-storage/qdrant --release-archive /path/to/qdrant-release.tar.gz \
  --scratch /tmp/fresh-mechanism-storage --out /mnt/h/RAGCompressionPilot/Validation/fresh-evidence
PYTHONDONTWRITEBYTECODE=1 "$PY" finalize.py --out /mnt/h/RAGCompressionPilot/Validation/fresh-evidence
```

M1 uses the original per-batch hash-shuffled order. M2 uses the verified
two-phase insertion-order permutation with seed 20261116. This controls only
the insertion order. The Qdrant construction seed is unavailable. Independent
rebuilds may differ across executions. The comparison CSV files use one-based
candidate ranks and leave rank blank outside the evaluated top five. Raw result
ledgers retain public API responses and their exact request parameters.

From this directory, run `sha256sum -c SHA256SUMS.txt` to verify the supplied files.
