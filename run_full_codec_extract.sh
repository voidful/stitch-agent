#!/usr/bin/env bash
set -u

cd "$(dirname "$0")"
mkdir -p taste_codec_full_shards taste_codec_full_logs

pids=()
for gpu in 0 1 2 3; do
  PYTHONUNBUFFERED=1 .venv-taste/bin/python extract_taste_codec_full.py \
    --worker-id "$gpu" \
    --num-workers 4 \
    --device "cuda:$gpu" \
    --batch-size 32 \
    --feature-workers 8 \
    --output-dir taste_codec_full_shards \
    >"taste_codec_full_logs/worker-${gpu}.log" 2>&1 &
  pids+=("$!")
  printf 'started worker=%s pid=%s gpu=%s\n' "$gpu" "$!" "$gpu"
done

status=0
for position in "${!pids[@]}"; do
  if ! wait "${pids[$position]}"; then
    printf 'worker=%s failed; see taste_codec_full_logs/worker-%s.log\n' \
      "$position" "$position" >&2
    status=1
  else
    printf 'worker=%s completed\n' "$position"
  fi
done
exit "$status"
