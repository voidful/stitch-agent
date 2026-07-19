# -*- coding: utf-8 -*-
"""Make a full-FT gemma4 checkpoint vLLM-servable.

Gemma4's KV-shared layers keep k_proj/v_proj/k_norm tensors in the base checkpoint that the HF
model doesn't expose as params, so the FSDP save dropped them. transformers ignores them (shared
KV), but vLLM's loader requires them. This copies those missing base tensors into the checkpoint
(training never updated them) and writes a bf16 copy for serving.
"""
import argparse, glob, json, struct, os
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="google/gemma-4-E4B-it")
args = ap.parse_args()

from huggingface_hub import snapshot_download
base_dir = snapshot_download(args.base, allow_patterns=["model.safetensors", "*.json", "tokenizer*", "*.jinja"])
base_sf = os.path.join(base_dir, "model.safetensors")
ckpt_sf = os.path.join(args.ckpt, "model.safetensors")

def keyset(f):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    return set(k for k in hdr if k != "__metadata__")

bk, mk = keyset(base_sf), keyset(ckpt_sf)
missing = sorted(bk - mk)
print(f"checkpoint tensors: {len(mk)}, base: {len(bk)}, missing-from-ckpt: {len(missing)}")

os.makedirs(args.out, exist_ok=True)
tensors = {}
with safe_open(ckpt_sf, framework="pt") as f:
    for k in f.keys():
        tensors[k] = f.get_tensor(k).to(torch.bfloat16)
with safe_open(base_sf, framework="pt") as f:
    for k in missing:
        tensors[k] = f.get_tensor(k).to(torch.bfloat16)
print(f"writing {len(tensors)} tensors (bf16) -> {args.out}")
save_file(tensors, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})

# copy the non-weight files (config, tokenizer, processor, chat template)
import shutil
for fn in os.listdir(args.ckpt):
    if fn.endswith((".json", ".jinja", ".model")) or fn.startswith("tokenizer"):
        shutil.copy2(os.path.join(args.ckpt, fn), os.path.join(args.out, fn))
# ensure processor_config.json present (needed by vLLM multimodal path)
for fn in ("processor_config.json", "chat_template.jinja"):
    src = os.path.join(base_dir, fn)
    if os.path.exists(src) and not os.path.exists(os.path.join(args.out, fn)):
        shutil.copy2(src, os.path.join(args.out, fn))
print("done.")
