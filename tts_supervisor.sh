#!/bin/bash
# Long-running supervisor for the ~6.5-day full TTS synthesis. Keeps the orchestrator (tts_run.py)
# alive across the whole run (it in turn auto-restarts dead workers; workers resume from meta.jsonl),
# reports progress, watches disk, and exits when the run reports ALL DONE (which notifies the agent to
# build+upload the HF dataset).
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # all models cached; avoid HF rate-limit burn
TOTAL=$(wc -l < segments_unique.jsonl)
while true; do
  if grep -q "ALL DONE" /tmp/tts_run.log 2>/dev/null; then
    echo "SUPERVISOR: ALL DONE detected at $(date -u +%H:%M)"; break
  fi
  # keep the orchestrator alive; if it died mid-run, clear stray workers and resume
  if ! pgrep -f "tts_run.py" >/dev/null 2>&1; then
    echo "SUPERVISOR: orchestrator not running, restarting (resume)"
    pkill -9 -f tts_worker.py 2>/dev/null || true
    sleep 8
    nohup python tts_run.py --segments segments_unique.jsonl --out run_out --gpus 0 1 2 3 \
      --n-max 4 --good-cer 0.05 --accept-cer 0.15 --target-lufs -23 --out-sr 24000 \
      >> /tmp/tts_run.log 2>&1 &
    sleep 60
  fi
  DONE=$(cat run_out/gpu*/meta.jsonl 2>/dev/null | wc -l)
  FREE=$(df -BG --output=avail "$ROOT_DIR" | tail -1 | tr -dc '0-9')
  echo "SUPERVISOR $(date -u +%m-%d_%H:%M): $DONE/$TOTAL ($(awk "BEGIN{printf \"%.1f\", 100*$DONE/$TOTAL}")%) | disk_free=${FREE}G | workers=$(pgrep -f tts_worker.py | wc -l)"
  if [ "${FREE:-999}" -lt 40 ]; then echo "SUPERVISOR: LOW DISK ${FREE}G — pausing checks"; fi
  sleep 1800
done
echo "SUPERVISOR_EXIT_ALL_DONE"
