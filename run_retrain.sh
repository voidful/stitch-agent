#!/bin/bash
# From-scratch 4-GPU FSDP full finetune of gemma-4-E4B-it on agent-sft-stitch-zh (sft_tokenized).
# Writes ckpt_e4b_stitch2. batch1 x grad_accum16 x 4gpu = eff batch 64 (known-good, avoids 262K-vocab OOM).
set -eo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
torchrun --nproc_per_node=4 --master_port=29517 train_sft.py \
  --model google/gemma-4-E4B-it \
  --data sft_tokenized \
  --output ckpt_e4b_stitch2 \
  --epochs 3 \
  --lr 1e-5 \
  --per-device-batch 1 \
  --grad-accum 16 \
  --save-steps 200 \
  --attn sdpa
echo "TRAIN_DONE"
