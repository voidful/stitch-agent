# -*- coding: utf-8 -*-
"""
Package synthesized clips + metadata into a HuggingFace audio dataset and push to the hub.

Reads one or more worker meta.jsonl files (each row has a relative `audio` path under its OUT dir),
resolves audio paths, and builds a datasets.Dataset with an Audio feature. Rows carry the source
text, provenance (record_id, seg_index, source), and QC fields (cer, accepted, duration, lufs_after)
so downstream users can filter (e.g. accepted-only) and audit loudness alignment.

Usage:
  python build_tts_dataset.py --runs run_out/gpu0 run_out/gpu1 ... --repo voidful/agent-sft-stitch-zh-tts \
      [--accepted-only] [--private] [--sr 24000]
"""
import os, json, argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="worker OUT dirs (each has meta.jsonl + audio/)")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sr", type=int, default=24000)
    ap.add_argument("--accepted-only", action="store_true")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--split", default="train")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from datasets import Dataset, Audio, Features, Value
    rows = []
    for run in args.runs:
        mp = os.path.join(run, "meta.jsonl")
        if not os.path.exists(mp):
            print("skip (no meta):", run); continue
        for line in open(mp):
            r = json.loads(line)
            if args.accepted_only and not r.get("accepted", True):
                continue
            ap_ = os.path.join(run, r["audio"])
            if not os.path.exists(ap_):
                continue
            rows.append({
                "audio": ap_,
                "text": r["text"],
                "record_id": r["record_id"],
                "seg_index": int(r["seg_index"]),
                "source": r.get("source", ""),
                "cer": float(r.get("cer", 0.0)),
                "accepted": bool(r.get("accepted", True)),
                "duration": float(r.get("duration", 0.0)),
                "lufs_after": float(r.get("lufs_after", 0.0)) if r.get("lufs_after") == r.get("lufs_after") else 0.0,
                "speaker": "hung_yi_lee",
            })
    print(f"rows: {len(rows)}  (accepted_only={args.accepted_only})")
    if not rows:
        print("no rows, abort"); return
    feats = Features({
        "audio": Audio(sampling_rate=args.sr), "text": Value("string"),
        "record_id": Value("string"), "seg_index": Value("int32"), "source": Value("string"),
        "cer": Value("float32"), "accepted": Value("bool"), "duration": Value("float32"),
        "lufs_after": Value("float32"), "speaker": Value("string"),
    })
    ds = Dataset.from_list(rows).cast(feats)
    print(ds)
    if args.dry_run:
        print("dry-run: not pushing"); return
    ds.push_to_hub(args.repo, split=args.split, private=args.private, token=True)
    print(f"pushed {len(ds)} clips -> https://huggingface.co/datasets/{args.repo}")

if __name__ == "__main__":
    main()
