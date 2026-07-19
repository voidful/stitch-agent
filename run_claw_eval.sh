#!/bin/bash
# Run the claw-eval-zh tw benchmark for ONE STITCH-S model, via the STITCH<->tools proxy, graded
# by a local judge (assumed already serving on $JUDGE_PORT). Usage:
#   run_claw_eval.sh <model_path> <tag> <suite> <agent_gpu>
# The model is served on :8010 (raw vLLM) and the proxy on :8000 (what OpenClaw talks to).
set -eo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="$1"; TAG="$2"; SUITE="${3:-all}"; AGENT_GPU="${4:-2}"
MODEL_ID="google/gemma-4-E4B-it"     # reuse the onboarded/authenticated custom provider id
PROXY_PORT=8000
UP_PORT=8010
JUDGE_PORT=8001
JUDGE_ID="google/gemma-4-31B-it"
CLAW="${CLAW_DIR:-/root/claw-eval-zh}"
export HF_TOKEN="${HF_TOKEN:-}"          # only needed if the model is not cached locally
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENAI_API_KEY=dummy
export OPENAI_BASE_URL="http://127.0.0.1:${JUDGE_PORT}/v1"

echo "=== serving $TAG model ($MODEL_PATH) on :$UP_PORT (GPU $AGENT_GPU) ==="
CUDA_VISIBLE_DEVICES=$AGENT_GPU VLLM_USE_V1=1 vllm serve "$MODEL_PATH" \
  --served-model-name "$MODEL_ID" --host 127.0.0.1 --port $UP_PORT --dtype bfloat16 \
  --gpu-memory-utilization 0.7 --max-model-len 81920 > /tmp/serve_${TAG}.log 2>&1 &
SERVE_PID=$!
PROXY_UPSTREAM="http://127.0.0.1:${UP_PORT}/v1" PROXY_MODEL_ID="$MODEL_ID" PROXY_PORT=$PROXY_PORT \
  python "$ROOT_DIR/stitch_proxy.py" > /tmp/proxy_${TAG}.log 2>&1 &
PROXY_PID=$!
trap "kill -9 $SERVE_PID $PROXY_PID 2>/dev/null || true" EXIT

echo "waiting for model endpoint on :$UP_PORT ..."
for i in $(seq 1 120); do
  if curl -s "http://127.0.0.1:${UP_PORT}/v1/models" >/dev/null 2>&1; then echo "model ready"; break; fi
  sleep 5
done

cd "$CLAW"
SUITE_ARG=(--suite "$SUITE"); [ "$SUITE" = "core" ] && SUITE_ARG=(--core)
python scripts/benchmark.py --language tw --model "$MODEL_ID" \
  --base-url "http://127.0.0.1:${PROXY_PORT}/v1" \
  --judge "openai/${JUDGE_ID}" \
  --no-upload --no-fail-fast --output-dir "$ROOT_DIR/results_${TAG}" \
  "${SUITE_ARG[@]}" 2>&1 | tee "/tmp/bench_${TAG}.log"

echo "=== done $TAG ==="
kill -9 $SERVE_PID $PROXY_PID 2>/dev/null || true
