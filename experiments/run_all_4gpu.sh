#!/usr/bin/env bash
set -euo pipefail

cd /work/scripts
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== STEP 1: Build 4-domain prompt bank (160 prompts) ==="
python3 collect_spec_corpus.py \
  --pair build_prompts \
  --out-dir /work/out \
  --prompts-file /work/out/prompts_160.json \
  --n-per-domain 40

run_gpu_pipeline() {
  local pair="$1"
  local gpu="$2"
  echo "[$pair] Starting corpus collection on GPU $gpu..."
  python3 collect_spec_corpus.py \
    --pair "$pair" \
    --gpu "$gpu" \
    --out-dir /work/out \
    --prompts-file /work/out/prompts_160.json \
    --max-new-tokens 128 \
    --top-k 64 > "/work/out/${pair}_corpus.log" 2>&1

  echo "[$pair] Corpus complete! Starting live gamma=5 speculative decoding on GPU $gpu..."
  python3 run_live_spec_gb300.py \
    --pair "$pair" \
    --gpu "$gpu" \
    --data-dir /work/out \
    --prompts-file /work/out/prompts_160.json \
    --gamma 5 \
    --max-new-tokens 96 \
    --top-k 64 > "/work/out/${pair}_live.log" 2>&1

  echo "[$pair] ALL COMPLETE on GPU $gpu!"
}

echo "=== STEP 2 & 3: Launch all 4 LLM families in parallel on GPUs 0-3 ==="
# Stagger starts by 12s to reduce concurrent unauthenticated HF Hub 429 bursts
run_gpu_pipeline qwen25  0 &
PID0=$!
sleep 12
run_gpu_pipeline qwen3   1 &
PID1=$!
sleep 12
run_gpu_pipeline r1_qwen 2 &
PID2=$!
sleep 12
run_gpu_pipeline olmo2   3 &
PID3=$!

FAIL=0
wait $PID0 || FAIL=1
wait $PID1 || FAIL=1
wait $PID2 || FAIL=1
wait $PID3 || FAIL=1

echo "ALL_WORKERS_FINISHED fail=$FAIL" > /work/out/ALL_DONE.txt
exit $FAIL
