#!/bin/bash
# Supervisor for the 2-workers-per-GPU multi run (tts_run_multi.py -> run_out2). Keeps the
# orchestrator alive, reports progress, exits at ALL DONE.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TOTAL=$(wc -l < segments_undone.jsonl)
while true; do
  if grep -q "ALL DONE" /tmp/tts_run2.log 2>/dev/null; then echo "SUPERVISOR2: ALL DONE at $(date -u +%H:%M)"; break; fi
  if ! pgrep -f "tts_run_multi.py" >/dev/null 2>&1; then
    echo "SUPERVISOR2: orchestrator down, restarting (resume)"
    pkill -9 -f tts_worker.py 2>/dev/null || true; sleep 8
    nohup python tts_run_multi.py --segments segments_undone.jsonl --out run_out2 --gpus 0 1 2 3 \
      --workers-per-gpu 2 --n-max 4 --good-cer 0.05 --accept-cer 0.15 --target-lufs -23 --out-sr 24000 \
      >> /tmp/tts_run2.log 2>&1 &
    sleep 60
  fi
  DONE2=$(cat run_out2/w*/meta.jsonl 2>/dev/null | wc -l)
  FREE=$(df -BG --output=avail "$ROOT_DIR" | tail -1 | tr -dc '0-9')
  echo "SUPERVISOR2 $(date -u +%m-%d_%H:%M): $DONE2/$TOTAL new + 74782 prior | disk=${FREE}G | workers=$(pgrep -f tts_worker.py | wc -l)"
  sleep 1800
done
echo "SUPERVISOR2_EXIT_ALL_DONE"
