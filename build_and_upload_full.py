# -*- coding: utf-8 -*-
"""Package the full 363K-clip TTS dataset and upload it RESUMABLY (the safe path for ~110 GB):
  1. assemble rows from all run dirs (run_out/gpu*, run_out2/w*, run_out3/w*),
  2. write parquet shards locally under tts_hub/data/ (skips shards already written -> resumable build),
  3. create the repo + upload_large_folder (resumable, backs off on HF rate limits, skips done files).
Re-running continues where it stopped for both the build and the upload."""
import os, json, glob, math, argparse

def gather_rows(sr):
    rows, seen = [], set()
    for run in sorted(glob.glob("run_out/gpu*") + glob.glob("run_out2/w*") + glob.glob("run_out3/w*")):
        mp = os.path.join(run, "meta.jsonl")
        if not os.path.exists(mp):
            continue
        for line in open(mp):
            r = json.loads(line)
            if r["seg_id"] in seen:
                continue
            ap = os.path.join(run, r["audio"])
            if not os.path.exists(ap):
                continue
            seen.add(r["seg_id"])
            la = r.get("lufs_after", 0.0)
            rows.append({
                "audio": ap, "text": r["text"], "record_id": r["record_id"],
                "seg_index": int(r["seg_index"]), "source": r.get("source", ""),
                "cer": float(r.get("cer", 0.0)), "accepted": bool(r.get("accepted", True)),
                "duration": float(r.get("duration", 0.0)),
                "lufs_after": float(la) if la == la else 0.0, "speaker": "hung_yi_lee",
            })
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="voidful/agent-sft-stitch-zh-tts")
    ap.add_argument("--sr", type=int, default=24000)
    ap.add_argument("--shards", type=int, default=220)
    ap.add_argument("--out", default="tts_hub")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    from datasets import Dataset, Audio, Features, Value
    feats = Features({
        "audio": Audio(sampling_rate=args.sr), "text": Value("string"), "record_id": Value("string"),
        "seg_index": Value("int32"), "source": Value("string"), "cer": Value("float32"),
        "accepted": Value("bool"), "duration": Value("float32"), "lufs_after": Value("float32"),
        "speaker": Value("string"),
    })
    datadir = os.path.join(args.out, "data")
    os.makedirs(datadir, exist_ok=True)
    N = args.shards

    if not args.skip_build:
        rows = gather_rows(args.sr)
        n = len(rows)
        print(f"rows: {n} -> {N} parquet shards (embedding FLAC bytes)", flush=True)
        for i in range(N):
            path = os.path.join(datadir, f"train-{i:05d}-of-{N:05d}.parquet")
            if os.path.exists(path) and os.path.getsize(path) > 100_000:  # resume: real shards are ~500MB
                continue
            lo, hi = i * n // N, (i + 1) * n // N
            sub = rows[lo:hi]
            # embed the actual FLAC bytes into the Audio column so the parquet is self-contained
            data = {
                "audio": [{"path": os.path.basename(r["audio"]), "bytes": open(r["audio"], "rb").read()} for r in sub],
                "text": [r["text"] for r in sub], "record_id": [r["record_id"] for r in sub],
                "seg_index": [r["seg_index"] for r in sub], "source": [r["source"] for r in sub],
                "cer": [r["cer"] for r in sub], "accepted": [r["accepted"] for r in sub],
                "duration": [r["duration"] for r in sub], "lufs_after": [r["lufs_after"] for r in sub],
                "speaker": [r["speaker"] for r in sub],
            }
            Dataset.from_dict(data).cast(feats).to_parquet(path)
            if (i + 1) % 10 == 0 or i == N - 1:
                print(f"  wrote shard {i+1}/{N} ({os.path.getsize(path)//1_000_000}MB)", flush=True)
        print("BUILD_DONE", flush=True)

    if not args.skip_upload:
        import time
        from huggingface_hub import HfApi
        api = HfApi()
        # create_repo can 429 under the shared account rate limit; retry with backoff
        for attempt in range(60):
            try:
                api.create_repo(args.repo, repo_type="dataset", exist_ok=True, token=True)
                break
            except Exception as e:
                if "429" in str(e) or "rate limit" in str(e).lower():
                    print(f"  create_repo rate-limited (attempt {attempt+1}), wait 300s", flush=True)
                    time.sleep(300)
                else:
                    raise
        # a minimal README so the viewer picks up the parquet config
        readme = os.path.join(args.out, "README.md")
        if not os.path.exists(readme):
            open(readme, "w").write(
                "---\nlanguage:\n- zh\nlicense: other\ntask_categories:\n- text-to-speech\n"
                "configs:\n- config_name: default\n  data_files:\n  - split: train\n    path: data/train-*.parquet\n---\n\n"
                "# agent-sft-stitch-zh-tts\n\nTTS-synthesized spoken chunks of voidful/agent-sft-stitch-zh "
                "(BlueMagpie-TTS, hung_yi_lee voice), with per-utterance loudness alignment (-23 LUFS) and "
                "best-of-N + Whisper-CER acceptance. Filter with the `accepted` column.\n")
        # upload_large_folder is resumable (skips already-uploaded files) and backs off on 429;
        # wrap in an outer retry so a hard rate-limit stretch just pauses and continues.
        for attempt in range(60):
            try:
                api.upload_large_folder(folder_path=args.out, repo_id=args.repo, repo_type="dataset")
                break
            except Exception as e:
                if "429" in str(e) or "rate limit" in str(e).lower():
                    print(f"  upload rate-limited (attempt {attempt+1}), wait 300s then resume", flush=True)
                    time.sleep(300)
                else:
                    raise
        print(f"UPLOAD_DONE -> https://huggingface.co/datasets/{args.repo}", flush=True)

if __name__ == "__main__":
    main()
