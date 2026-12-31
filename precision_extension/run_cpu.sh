#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
sha256sum -c PROTOCOL.sha256
python resume_check.py
python test_cpu.py
if [ ! -f results/historical_snapshot.json ]; then python historical.py; fi
python -u run.py
python -u analyze.py
python -u verify.py
python figures.py
python historical.py
python report.py
