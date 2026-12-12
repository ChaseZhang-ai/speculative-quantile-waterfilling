#!/usr/bin/env bash
set -euo pipefail
mkdir -p /work/out /work/hf_cache
export HF_HOME=/work/hf_cache
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "[1/3] Building 96 archive-disjoint fresh prompts..."
python3 /work/run_fresh_replication.py \
  --mode build_prompts \
  --archive-prompts /work/prompts_160.json \
  --out-dir /work/out

echo "[2/3] Collecting Qwen3 (GPU 0) and OLMo-2 (GPU 1) in parallel..."
python3 /work/run_fresh_replication.py \
  --mode collect_pair --pair qwen3 --gpu 0 \
  --archive-prompts /work/prompts_160.json \
  --out-dir /work/out > /work/out/qwen3.log 2>&1 &
PID0=$!

python3 /work/run_fresh_replication.py \
  --mode collect_pair --pair olmo2 --gpu 1 \
  --archive-prompts /work/prompts_160.json \
  --out-dir /work/out > /work/out/olmo2.log 2>&1 &
PID1=$!

wait $PID0
wait $PID1

echo "[3/3] Running engineering pilot gate, frozen fitting, independent scalar audit, and 2,000-rep bootstrap..."
python3 /work/run_fresh_replication.py \
  --mode analyze \
  --archive-prompts /work/prompts_160.json \
  --out-dir /work/out

echo "ALL_DONE" > /work/out/DONE
echo "FRESH_REPLICATION_ALL_DONE"
