#!/usr/bin/env python3
"""Verify the uploaded full codec dataset at the current Hub revision."""

from __future__ import annotations

import argparse
import json

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download


DEFAULT_REPO_ID = "voidful/agent-sft-stitch-zh-tts-taste-codec-chat-sample"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--expected-shards", type=int, default=240)
    parser.add_argument("--expected-dialogues", type=int, default=37362)
    parser.add_argument("--expected-speech-segments", type=int, default=229434)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api = HfApi(token=True)
    files = api.list_repo_files(
        args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        token=True,
    )
    data_files = sorted(
        path for path in files if path.startswith("data/train-") and path.endswith(".parquet")
    )
    sft_files = sorted(
        path for path in files if path.startswith("sft/train-") and path.endswith(".parquet")
    )
    if len(data_files) != args.expected_shards or len(sft_files) != args.expected_shards:
        raise RuntimeError(
            f"Remote shard count mismatch: default={len(data_files)} sft={len(sft_files)}"
        )
    if [path.removeprefix("data/") for path in data_files] != [
        path.removeprefix("sft/") for path in sft_files
    ]:
        raise RuntimeError("Remote default and SFT shard names do not match")

    stats_path = hf_hub_download(
        args.repo_id,
        "stats.json",
        repo_type="dataset",
        revision=args.revision,
        token=True,
    )
    stats = json.loads(open(stats_path, encoding="utf-8").read())
    if stats["dialogues"] != args.expected_dialogues:
        raise RuntimeError(f"Remote dialogue count mismatch: {stats['dialogues']}")
    if stats["speech_segments"] != args.expected_speech_segments:
        raise RuntimeError(
            f"Remote speech segment count mismatch: {stats['speech_segments']}"
        )

    rich_path = hf_hub_download(
        args.repo_id,
        data_files[0],
        repo_type="dataset",
        revision=args.revision,
        token=True,
    )
    sft_path = hf_hub_download(
        args.repo_id,
        sft_files[0],
        repo_type="dataset",
        revision=args.revision,
        token=True,
    )
    rich = pq.read_table(rich_path, columns=["input_ids", "labels", "length"])
    sft = pq.read_table(sft_path)
    if not rich.equals(sft):
        raise RuntimeError("Remote rich and SFT training tensors differ")
    print(
        json.dumps(
            {
                "revision": args.revision,
                "default_shards": len(data_files),
                "sft_shards": len(sft_files),
                "dialogues": stats["dialogues"],
                "speech_segments": stats["speech_segments"],
                "codec_tokens": stats["codec_tokens"],
                "sample_rows": rich.num_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    print("REMOTE VALIDATION PASSED", flush=True)


if __name__ == "__main__":
    main()
