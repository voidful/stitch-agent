# -*- coding: utf-8 -*-
"""Build the PER-RECORD voiced-agent dataset: each row = one complete agent dialogue from
voidful/agent-sft-stitch-zh (id/source/user/msg/available_tools/scores) + the ordered list of its
spoken segments WITH audio (nested list feature, FLAC bytes embedded). Uploaded as the `records`
config (default) of voidful/agent-sft-stitch-zh-tts; the existing per-clip parquet stays as `clips`.

Resumable: parquet shards under tts_hub/records/ are skipped if already written; upload via
upload_large_folder (resumable, backs off on 429)."""
import os, json, glob, argparse

def build_text_audio_map():
    tmap = {}
    for run in glob.glob("run_out/gpu*") + glob.glob("run_out2/w*") + glob.glob("run_out3/w*"):
        mp = os.path.join(run, "meta.jsonl")
        if not os.path.exists(mp):
            continue
        for l in open(mp):
            r = json.loads(l)
            if r["text"] in tmap:
                continue
            p = os.path.join(run, r["audio"])
            if os.path.exists(p):
                tmap[r["text"]] = (p, float(r["cer"]), bool(r["accepted"]),
                                   float(r["duration"]), float(r.get("lufs_after") or 0.0))
    return tmap

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="voidful/agent-sft-stitch-zh-tts")
    ap.add_argument("--out", default="tts_hub")
    ap.add_argument("--shards", type=int, default=240)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    import datasets
    from datasets import Dataset, Audio, Features, Value
    from tts_pipeline import spoken_segments

    SCORE_KEYS = ["total_score", "speech_first_score", "tool_waiting_safety_score",
                  "temporal_causality_score", "incremental_update_score", "stitch_markup_score",
                  "silence_gap_score", "grounding_score", "naturalness_score"]
    feats = Features({
        "id": Value("string"), "source": Value("string"), "user": Value("string"),
        "msg": Value("string"), "available_tools": Value("string"), "speaker": Value("string"),
        "num_spoken": Value("int32"),
        **{k: Value("float32") for k in SCORE_KEYS},
        "spoken": [{
            "seg_index": Value("int32"), "text": Value("string"), "audio": Audio(sampling_rate=24000),
            "cer": Value("float32"), "accepted": Value("bool"),
            "duration": Value("float32"), "lufs_after": Value("float32"),
        }],
    })

    recdir = os.path.join(args.out, "records")
    os.makedirs(recdir, exist_ok=True)

    if not args.skip_build:
        tmap = build_text_audio_map()
        print(f"text->audio map: {len(tmap)}", flush=True)
        ds = datasets.load_dataset("voidful/agent-sft-stitch-zh", split="train")
        n = len(ds) if not args.limit else min(args.limit, len(ds))
        N = args.shards
        print(f"records: {n} -> {N} shards", flush=True)

        def tools_of(rec):
            try:
                return json.dumps((json.loads(rec["input"]) if isinstance(rec["input"], str)
                                   else rec["input"]).get("available_tools", []), ensure_ascii=False)
            except Exception:
                return "[]"

        def build_row(rec):
            spoken = []
            for j, t in enumerate(spoken_segments(rec["msg"])):
                a = tmap.get(t)
                if not a:
                    continue
                spoken.append({"seg_index": j, "text": t,
                               "audio": {"path": os.path.basename(a[0]), "bytes": open(a[0], "rb").read()},
                               "cer": a[1], "accepted": a[2], "duration": a[3], "lufs_after": a[4]})
            row = {"id": rec.get("id", ""), "source": rec.get("source", ""), "user": rec.get("user", ""),
                   "msg": rec["msg"], "available_tools": tools_of(rec), "speaker": "hung_yi_lee",
                   "num_spoken": len(spoken), "spoken": spoken}
            for k in SCORE_KEYS:
                v = rec.get(k)
                row[k] = float(v) if isinstance(v, (int, float)) else 0.0
            return row

        for i in range(N):
            path = os.path.join(recdir, f"train-{i:05d}-of-{N:05d}.parquet")
            if os.path.exists(path) and os.path.getsize(path) > 100_000:
                continue
            lo, hi = i * n // N, (i + 1) * n // N
            rows = [build_row(ds[k]) for k in range(lo, hi)]
            Dataset.from_list(rows).cast(feats).to_parquet(path)
            if (i + 1) % 10 == 0 or i == N - 1:
                print(f"  shard {i+1}/{N} ({os.path.getsize(path)//1_000_000}MB, {len(rows)} recs)", flush=True)
        print("BUILD_DONE", flush=True)

    if not args.skip_upload:
        import time
        from huggingface_hub import HfApi
        api = HfApi()
        # README: two configs, records (default) + clips (the existing per-clip parquet)
        readme = os.path.join(args.out, "README.md")
        open(readme, "w").write(
            "---\nlanguage:\n- zh\nlicense: other\ntask_categories:\n- text-to-speech\n- audio-to-audio\n"
            "configs:\n"
            "- config_name: records\n  default: true\n  data_files:\n  - split: train\n    path: records/train-*.parquet\n"
            "- config_name: clips\n  data_files:\n  - split: train\n    path: data/train-*.parquet\n---\n\n"
            "# agent-sft-stitch-zh-tts\n\n"
            "Voiced version of [voidful/agent-sft-stitch-zh](https://huggingface.co/datasets/voidful/agent-sft-stitch-zh): "
            "the STITCH-S spoken chunks synthesized with BlueMagpie-TTS (hung_yi_lee voice), per-utterance "
            "loudness-aligned to -23 LUFS, best-of-N + Whisper-CER accepted.\n\n"
            "## Configs\n"
            "- **records** (default): one row per agent dialogue — `id/source/user/msg` (full STITCH-S "
            "trajectory) + `available_tools` + STITCH quality scores + `spoken` (ordered list of the "
            "utterances, each with `audio`, `text`, `seg_index`, `cer`, `accepted`, `duration`, `lufs_after`).\n"
            "- **clips**: one row per spoken utterance (flat), for plain TTS use. Filter with `accepted`.\n")
        for attempt in range(60):
            try:
                api.create_repo(args.repo, repo_type="dataset", exist_ok=True, token=True)
                api.upload_large_folder(folder_path=args.out, repo_id=args.repo, repo_type="dataset")
                break
            except Exception as e:
                if "429" in str(e) or "rate limit" in str(e).lower():
                    print(f"  rate-limited (attempt {attempt+1}), wait 300s", flush=True); time.sleep(300)
                else:
                    raise
        print(f"UPLOAD_DONE -> https://huggingface.co/datasets/{args.repo}", flush=True)

if __name__ == "__main__":
    main()
