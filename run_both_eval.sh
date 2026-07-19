#!/bin/bash
# Run the full tw suite for both models sequentially (judge assumed serving on :8001).
set -eo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
echo "########## MODEL 1: Marlow-strict ##########"
bash run_claw_eval.sh serve_marlow marlow_full all 2
echo "########## MODEL 2: current (agent-sft-stitch-zh) ##########"
bash run_claw_eval.sh serve_current current_full all 2
echo "########## BOTH DONE ##########"
