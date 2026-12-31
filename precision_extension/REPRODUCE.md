# Reproduction instructions

This is a separately scoped CPU-only supplement. Do not run any historical study launcher. CUDA_VISIBLE_DEVICES is set to an empty string in all experiment entry points.

## Archive integrity

From the bundle root, run `sha256sum -c SHA256SUMS.txt`. The source input freeze and per-shard original hashes are in results/manifest.json; copied clean arrays have independent hashes in results/verification.json.

## Run on Ubuntu-RAG

Use Python 3.12 and install requirements.txt in an isolated environment. From this directory, `./run_cpu.sh` resumes completed arm checkpoints and reruns analysis/verification. For a new complete rerun from the archive, use a new output directory:

```bash
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python portable.py --destination /tmp/precision_replication
```

The standalone replication verifies the copied Float32 array hashes, independently builds each index, compares all 108,000 query-arm rankings and scores against archived output, and never accesses historical datasets. Timings and RSS are inherently machine/run dependent. On the original Ubuntu-RAG host, run.py uses original read-only verified shards and writes only supplementary outputs. On either host, `python analyze.py` regenerates analysis from raw results, `python figures.py` regenerates publication graphics, and `python report.py` regenerates formatted tables and report. No embedding model is needed.

The statistical plan was locked before retrieval in PROTOCOL.md, with its own SHA-256. The historical comparison is a read-only snapshot taken during execution and repeated after completion; it includes local primary release/results and Windows primary/M1/M2 evidence. Historical data outside these named directories were never opened for writing. Input shards are read-only. The study uses CPU FAISS IVF-Flat rather than the primary study's Qdrant HNSW, and does not claim to replicate its index implementation.

Raw output schema: every arm contains arrays aligned to results/queries.json, document arrays aligned to results/docids.json; rankings use zero-based corpus row IDs. Distortion scores are per query over all corpus rows; vector RMSE and cosine distortion use normalized reconstructions vs normalized FP32. Batch timings are repeated across queries in the same batch and must not be treated as independent latency measurements. The stored payload bytes represent actually constructed codes, but decoded Float32 arrays are used for search, so compressed storage estimates are not measured native search memory.

The checkpoint unit is an entire arm; an incomplete temporary file is not a checkpoint. Resume retains completed arm files. For an independent rerun, use portable.py rather than deleting recorded results.

## Additional replication and memory audit

The full independent replication was executed and archived under results/replication_raw, with per-arm agreement in results/full_replication.json. To reproduce the isolated working-memory audit, run `CUDA_VISIBLE_DEVICES="" python memory_audit.py` (30 isolated child processes, sequential). This is a descriptive audit with first-batch search and complete ANN0 build; /proc RSS and getrusage high-water are distinct kernel counters and may differ slightly. It is not a native quantized memory measurement. Use a working copy if you wish to regenerate derived output files while retaining the checksum-locked archive unchanged.

Configuration is machine-readable in results/config.json. The primary timing run occurred on the shared Ubuntu-RAG host, with fixed arm order and a concurrent read-only historical checksum scan; latency is a descriptive batch measurement rather than an isolated crossover performance benchmark.
