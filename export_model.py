# -*- coding: utf-8 -*-
"""Cast the fp32 finetuned checkpoint to bf16 (halves size) and push to the Hub."""
import os, argparse, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="ckpt_e4b_stitch")
ap.add_argument("--out", default="gemma4_e4b_stitch_zh_bf16")
ap.add_argument("--repo", default="voidful/gemma-4-E4B-stitch-zh")
ap.add_argument("--no-push", action="store_true")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.ckpt)
# load directly as bf16 (fp32 -> bf16); keep the separately-trained lm_head (do not re-tie)
model = AutoModelForImageTextToText.from_pretrained(args.ckpt, dtype=torch.bfloat16)
model.config.tie_word_embeddings = False
model.save_pretrained(args.out, safe_serialization=True)
tok.save_pretrained(args.out)
sz = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out)
         if f.endswith(".safetensors")) / 1e9
print(f"Saved bf16 model -> {args.out} ({sz:.1f} GB weights)")

if args.no_push:
    raise SystemExit
token = os.environ.get("HF_TOKEN")
if not token:
    print("HF_TOKEN not set; skipping push.")
    raise SystemExit

CARD = """---
license: gemma
base_model: google/gemma-4-E4B-it
datasets:
- voidful/agent-sft-stitch-zh
language:
- zh
pipeline_tag: text-generation
tags:
- stitch-s
- speech-first
- agent
- tool-use
- tts
- zh-TW
- full-finetune
---

# gemma-4-E4B-stitch-zh

`google/gemma-4-E4B-it` **fully finetuned** (language model; vision tower frozen) on
[`voidful/agent-sft-stitch-zh`](https://huggingface.co/datasets/voidful/agent-sft-stitch-zh) —
a Traditional-Chinese **Agent-STITCH-S** speech-first voice-assistant dataset.

The model produces speech-first agent trajectories: a safe spoken opening, then interleaved
`[SOPR]…[EOPR]` reasoning, `<TOOL_CALL>{…}</TOOL_CALL>` tool calls, short spoken "waiting" lines
covering tool latency, and a final spoken answer ending with `[EOR]`. Every spoken chunk is
TTS-ready (no code/paths/urls/symbols read aloud; numbers spoken out).

## Training
- Full finetune of the language model (7.77B trainable; vision tower frozen), FSDP on 4×H200.
- Loss masked on the prompt and on `<TOOL_RESULT>` spans (tool results are environment-provided).
- 3 epochs, effective batch 64, lr 1e-5 cosine, max_len 6144. Loss 1.23 → ~0.14.

## Inference (STITCH-S loop)
Build the prompt as `system` (STITCH-S instructions + available tools) + `user`. Generate until
`<TOOL_CALL>`, execute the real tool, inject `<TOOL_RESULT>{…}</TOOL_RESULT>`, then continue
generating until `[EOR]`.

## Data pipeline
Source dialogues were converted from `voidful/agent-sft` with `google/gemma-4-31B-it`, scored on an
8-dim/16-pt rubric, and filtered to `total_score >= 12` plus a complete tool_call↔result check.
"""

from huggingface_hub import HfApi
api = HfApi(token=token)
api.create_repo(args.repo, repo_type="model", exist_ok=True)
model.push_to_hub(args.repo, token=token, safe_serialization=True)
tok.push_to_hub(args.repo, token=token)
api.upload_file(path_or_fileobj=CARD.encode("utf-8"), path_in_repo="README.md",
                repo_id=args.repo, repo_type="model")
print(f"Pushed -> https://huggingface.co/{args.repo}")
