# -*- coding: utf-8 -*-
"""Carve a diverse N-clip audition sample from whatever the full run has already synthesized, and push
it to a sample HF repo. Stratified across source and text-length so the sample showcases the voice on
varied utterances rather than just the first (hermes-heavy) records."""
import os, json, glob, argparse, random

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=sorted(glob.glob("run_out/gpu*")))
    ap.add_argument("--repo", default="voidful/agent-sft-stitch-zh-tts-sample")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--sr", type=int, default=24000)
    ap.add_argument("--accepted-only", action="store_true", default=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = []
    for run in args.runs:
        mp = os.path.join(run, "meta.jsonl")
        if not os.path.exists(mp):
            continue
        for line in open(mp):
            r = json.loads(line)
            if args.accepted_only and not r.get("accepted", True):
                continue
            ap_ = os.path.join(run, r["audio"])
            if os.path.exists(ap_):
                r["_path"] = ap_
                rows.append(r)
    print(f"available accepted clips: {len(rows)}")

    def lbucket(n):
        return "s" if n <= 25 else ("m" if n <= 60 else ("l" if n <= 120 else "xl"))
    # stratify by (source, length bucket)
    from collections import defaultdict
    strata = defaultdict(list)
    for r in rows:
        strata[(r.get("source", ""), lbucket(len(r["text"])))].append(r)
    rng = random.Random(13)
    for v in strata.values():
        rng.shuffle(v)
    # round-robin draw across strata until we hit n
    picked, keys = [], list(strata.keys())
    rng.shuffle(keys)
    i = 0
    while len(picked) < min(args.n, len(rows)):
        k = keys[i % len(keys)]; i += 1
        if strata[k]:
            picked.append(strata[k].pop())
        if i > len(keys) * (len(rows) + 1):
            break
    print(f"sampled: {len(picked)}")
    from collections import Counter
    print("by source:", dict(Counter(r.get('source', '') for r in picked)))
    print("by len-bucket:", dict(Counter(lbucket(len(r['text'])) for r in picked)))

    from datasets import Dataset, Audio, Features, Value
    data = [{
        "audio": r["_path"], "text": r["text"], "record_id": r["record_id"],
        "seg_index": int(r["seg_index"]), "source": r.get("source", ""),
        "cer": float(r.get("cer", 0.0)), "accepted": bool(r.get("accepted", True)),
        "duration": float(r.get("duration", 0.0)),
        "lufs_after": float(r.get("lufs_after", 0.0)) if r.get("lufs_after") == r.get("lufs_after") else 0.0,
        "speaker": "hung_yi_lee",
    } for r in picked]
    feats = Features({
        "audio": Audio(sampling_rate=args.sr), "text": Value("string"), "record_id": Value("string"),
        "seg_index": Value("int32"), "source": Value("string"), "cer": Value("float32"),
        "accepted": Value("bool"), "duration": Value("float32"), "lufs_after": Value("float32"),
        "speaker": Value("string"),
    })
    ds = Dataset.from_list(data).cast(feats)
    print(ds)
    if args.dry_run:
        print("dry-run: not pushing"); return
    ds.push_to_hub(args.repo, split="train", token=True)
    print(f"pushed {len(ds)} -> https://huggingface.co/datasets/{args.repo}")

if __name__ == "__main__":
    main()
