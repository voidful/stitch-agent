# -*- coding: utf-8 -*-
"""Push the already-built local sample (sample_5k_local/) to HF. Separated so a patient retry loop can
re-attempt the exact same fixed sample without re-selecting, and only touches HF at push time."""
import sys
from datasets import load_from_disk
repo = sys.argv[1] if len(sys.argv) > 1 else "voidful/agent-sft-stitch-zh-tts-sample"
ds = load_from_disk("sample_5k_local")
ds.push_to_hub(repo, split="train", token=True)
print(f"pushed {len(ds)} clips -> https://huggingface.co/datasets/{repo}")
