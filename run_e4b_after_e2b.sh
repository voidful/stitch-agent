#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv-taste/bin/python}"
cd "$ROOT_DIR"

E2B_PID_FILE="train_codec_sft_36k.pid"
E2B_LOG="train_codec_sft_36k.log"
E4B_BASE="gemma4_e4b_stitch_zh_bf16"
E4B_EXPANDED="gemma4_e4b_taste_codec"
SOURCE_DATA="gemma4_e2b_codec_multiturn_full/sft"
E4B_OUTPUT="ckpt_e4b_taste_codec_sft_36k"

if [[ ! -f "$E2B_PID_FILE" ]]; then
  echo "Missing E2B PID file: $E2B_PID_FILE" >&2
  exit 1
fi

e2b_pid="$(cat "$E2B_PID_FILE")"
echo "Waiting for E2B launcher PID $e2b_pid"
while kill -0 "$e2b_pid" 2>/dev/null; do
  sleep 60
done

if ! grep -q "Saved final model to" "$E2B_LOG" || grep -q "Traceback" "$E2B_LOG"; then
  echo "E2B did not finish cleanly; refusing to start E4B" >&2
  exit 1
fi
echo "E2B completed cleanly"

if [[ ! -f "$E4B_EXPANDED/config.json" ]]; then
  "$PYTHON_BIN" expand_gemma4_codec_vocab.py \
    --base-model "$E4B_BASE" \
    --output-dir "$E4B_EXPANDED" \
    --chat-template "$E4B_BASE/chat_template.jinja" \
    --max-shard-size 5GB
fi

prepare_windows() {
  local max_length="$1"
  local output="gemma4_codec_sft_windows_${max_length}"
  if [[ ! -f "$output/stats.json" ]]; then
    "$PYTHON_BIN" prepare_codec_sft_windows.py \
      --source "$SOURCE_DATA" \
      --output "$output" \
      --max-length "$max_length" \
      --overlap 4096 \
      --max-prefix 4096 >&2
  fi
  printf '%s\n' "$output"
}

smoke_test() {
  local data="$1"
  local suffix="$2"
  MASTER_PORT=29541 ./run_codec_sft.sh \
    --model "$E4B_EXPANDED" \
    --data "$data" \
    --output "ckpt_e4b_taste_codec_smoke_${suffix}" \
    --longest 4 \
    --max-steps 1 \
    --grad-accum 1 \
    --sync-each-batch \
    --pad-to-multiple 1024 \
    --save-strategy no \
    --skip-final-save \
    --no-resume \
    --num-workers 0 \
    --logging-steps 1 \
    --loss-chunk-size 256 \
    --attn flex_attention
}

data_24k="$(prepare_windows 24576)"
if smoke_test "$data_24k" 24576; then
  training_data="$data_24k"
else
  echo "E4B 24K smoke test failed; retrying with 16K windows" >&2
  data_16k="$(prepare_windows 16384)"
  smoke_test "$data_16k" 16384
  training_data="$data_16k"
fi

echo "Starting E4B full SFT with $training_data"
exec env MASTER_PORT=29543 ./run_codec_sft.sh \
  --model "$E4B_EXPANDED" \
  --data "$training_data" \
  --output "$E4B_OUTPUT" \
  --epochs 1 \
  --lr 1e-5 \
  --per-device-batch 1 \
  --grad-accum 4 \
  --sync-each-batch \
  --pad-to-multiple 1024 \
  --warmup-ratio 0.03 \
  --save-steps 200 \
  --save-total-limit 1 \
  --logging-steps 1 \
  --loss-chunk-size 256 \
  --attn flex_attention
