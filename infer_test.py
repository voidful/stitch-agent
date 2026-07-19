# -*- coding: utf-8 -*-
"""Quick sanity check: load the finetuned E4B and generate STITCH-S trajectories for a few
real prompts (system STITCH instructions + tools + user). Prints output and flags whether the
expected markup appears."""
import os, json, argparse, torch, datasets
from transformers import AutoTokenizer, AutoModelForImageTextToText
import prepare_sft_data as P

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="ckpt_e4b_stitch")
ap.add_argument("--n", type=int, default=4)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.ckpt)
model = AutoModelForImageTextToText.from_pretrained(args.ckpt, dtype=torch.bfloat16).to("cuda:0").eval()

ds = datasets.load_dataset("voidful/agent-sft-stitch-zh", split="train")
# take a spread of sources
picks, seen = [], set()
for r in ds:
    if r["source"] in seen:
        continue
    picks.append(r); seen.add(r["source"])
    if len(picks) >= args.n:
        break

for r in picks:
    msgs, _ = P.build_messages(r)
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=512, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)
    has = lambda s: s in gen
    print("\n" + "=" * 80)
    print(f"SOURCE={r['source']}  user={r['user'][:90]}")
    print(f"markup: opening_before_SOPR={gen.lstrip()[:6] != '[SOPR]'} "
          f"[SOPR]={has('[SOPR]')} [EOPR]={has('[EOPR]')} <TOOL_CALL>={has('<TOOL_CALL>')} [EOR]={has('[EOR]')}")
    print("--- generated (first 900 chars) ---")
    print(gen[:900])
