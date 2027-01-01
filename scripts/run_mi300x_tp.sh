#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
MODEL_32B="${MODEL_32B:-Qwen/Qwen2.5-32B-Instruct}"
SMOKE_MODEL="${SMOKE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
OUT_DIR="${OUT_DIR:-results}"

echo "=== [1/4] Quick TP=2 GPU Smoke Test & Correctness Verify ==="
"$TORCHRUN_BIN" --standalone --nproc_per_node=2 benchmarks/benchmark_tp.py \
  --model "$SMOKE_MODEL" \
  --suite all \
  --smoke-test \
  --verify \
  --device cuda \
  --dtype bfloat16 \
  --output-dir "$OUT_DIR" \
  --tag tp2_smoke_verify

echo "=== [2/4] Qwen2.5-32B-Instruct TP=1/2/4/8 Scaling Suite ==="
for TP in 1 2 4 8; do
  echo "--- Running TP=${TP} ---"
  "$TORCHRUN_BIN" --standalone --nproc_per_node="${TP}" benchmarks/benchmark_tp.py \
    --config configs/mi300x_32b_tp.yaml \
    --model "$MODEL_32B" \
    --suite engine \
    --output-dir "$OUT_DIR" \
    --tag "mi300x_32b_tp${TP}_engine"
done

echo "=== [3/4] Qwen2.5-32B-Instruct TP=4 Chunked Prefill Suite ==="
"$TORCHRUN_BIN" --standalone --nproc_per_node=4 benchmarks/benchmark_tp.py \
  --config configs/mi300x_32b_tp.yaml \
  --model "$MODEL_32B" \
  --suite chunked \
  --output-dir "$OUT_DIR" \
  --tag mi300x_32b_tp4_chunked

echo "=== [4/4] AllReduce Comm Breakdown (TP=2/4/8, B=1,8) ==="
for TP in 2 4 8; do
  echo "--- Profiling Comm TP=${TP} ---"
  "$TORCHRUN_BIN" --standalone --nproc_per_node="${TP}" benchmarks/benchmark_tp.py \
    --config configs/mi300x_32b_tp.yaml \
    --model "$MODEL_32B" \
    --suite engine \
    --batch-sizes 1 8 \
    --profile-comm \
    --repeats 2 \
    --output-dir "$OUT_DIR" \
    --tag "mi300x_32b_tp${TP}_comm"
done

echo "=== Done! Results saved under ${SCRIPT_DIR}/../${OUT_DIR} ==="
