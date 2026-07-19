#!/bin/bash
# Baseline: run claw-eval-zh tw on the UN-FINETUNED google/gemma-4-E4B-it using vLLM NATIVE
# tool-calling (gemma4 parser) -- NO STITCH proxy. Served directly on :8000 (the port OpenClaw's
# custom provider points at). Judge (gemma-31B) assumed serving on :8001.
#   run_base_eval.sh <tag> <suite> <agent_gpu>
set -eo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${1:-base_full}"; SUITE="${2:-all}"; AGENT_GPU="${3:-0}"
MODEL_ID="google/gemma-4-E4B-it"
PORT=8000
JUDGE_PORT=8001
JUDGE_ID="google/gemma-4-31B-it"
CLAW="${CLAW_DIR:-/root/claw-eval-zh}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENAI_API_KEY=dummy
export OPENAI_BASE_URL="http://127.0.0.1:${JUDGE_PORT}/v1"

echo "=== serving BASE $MODEL_ID on :$PORT (GPU $AGENT_GPU) with native gemma4 tool-calling ==="
# max-model-len 81920 > OpenClaw contextWindow (65536) + completion budget (8192), so native
# tool-calling prompts (full system + tool schemas + files) never 400 on context length.
CUDA_VISIBLE_DEVICES=$AGENT_GPU VLLM_USE_V1=1 vllm serve "$MODEL_ID" \
  --served-model-name "$MODEL_ID" --host 127.0.0.1 --port $PORT --dtype bfloat16 \
  --gpu-memory-utilization 0.7 --max-model-len 81920 \
  --enable-auto-tool-choice --tool-call-parser gemma4 \
  > /tmp/serve_${TAG}.log 2>&1 &
SERVE_PID=$!
trap "kill -9 $SERVE_PID 2>/dev/null || true" EXIT

echo "waiting for base model endpoint on :$PORT ..."
for i in $(seq 1 120); do
  if curl -s "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then echo "model ready"; break; fi
  sleep 5
done

cd "$CLAW"
SUITE_ARG=(--suite "$SUITE"); [ "$SUITE" = "core" ] && SUITE_ARG=(--core)
python scripts/benchmark.py --language tw --model "$MODEL_ID" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --judge "openai/${JUDGE_ID}" \
  --no-upload --no-fail-fast --output-dir "$ROOT_DIR/results_${TAG}" \
  "${SUITE_ARG[@]}" 2>&1 | tee "/tmp/bench_${TAG}.log"

echo "=== done $TAG ==="
kill -9 $SERVE_PID 2>/dev/null || true
