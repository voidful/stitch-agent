#!/usr/bin/env python3
"""Replace the Hugging Face sample repository with the full codec dataset."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import httpx
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError


DEFAULT_REPO_ID = "voidful/agent-sft-stitch-zh-tts-taste-codec-chat-sample"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="gemma4_e2b_codec_multiturn_full")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--private", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--max-retries", type=int, default=12)
    return parser.parse_args()


def retry_delay(error: Exception, attempt: int) -> float:
    response = getattr(error, "response", None)
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return max(1.0, float(retry_after) + 1.0)
            except ValueError:
                pass
    return min(300.0, 5.0 * 2**attempt) + random.random() * 3.0


def call_with_retry(description: str, operation, max_retries: int):
    for attempt in range(max_retries + 1):
        try:
            return operation()
        except HfHubHTTPError as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status not in {429, 500, 502, 503, 504} or attempt == max_retries:
                raise
            delay = retry_delay(error, attempt)
            print(
                f"{description} failed with HTTP {status}; retrying in "
                f"{delay:.1f}s ({attempt + 1}/{max_retries})",
                flush=True,
            )
            time.sleep(delay)
        except (httpx.TransportError, ConnectionError, TimeoutError, OSError) as error:
            if attempt == max_retries:
                raise
            delay = retry_delay(error, attempt)
            print(
                f"{description} failed with {type(error).__name__}; retrying in "
                f"{delay:.1f}s ({attempt + 1}/{max_retries})",
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("Retry loop terminated unexpectedly")


def validate_local_folder(path: Path) -> None:
    required = [path / "README.md", path / "stats.json", path / "taste_codec_vocab.json"]
    missing = [str(item) for item in required if not item.is_file()]
    data_files = sorted((path / "data").glob("train-*.parquet"))
    sft_files = sorted((path / "sft").glob("train-*.parquet"))
    if missing:
        raise FileNotFoundError(f"Missing dataset metadata: {', '.join(missing)}")
    if not data_files or len(data_files) != len(sft_files):
        raise RuntimeError(
            f"Invalid shard counts: default={len(data_files)} sft={len(sft_files)}"
        )
    if [item.name for item in data_files] != [item.name for item in sft_files]:
        raise RuntimeError("Default and SFT shard names do not match")
    print(
        f"Validated local upload folder: {len(data_files)} default + "
        f"{len(sft_files)} SFT shards",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    validate_local_folder(dataset_dir)
    api = HfApi(token=True)
    call_with_retry(
        "create_repo",
        lambda: api.create_repo(
            args.repo_id,
            repo_type="dataset",
            private=args.private,
            exist_ok=True,
        ),
        args.max_retries,
    )
    commit = call_with_retry(
        "upload_folder",
        lambda: api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=dataset_dir,
            allow_patterns=[
                "README.md",
                "stats.json",
                "taste_codec_vocab.json",
                "data/*.parquet",
                "sft/*.parquet",
            ],
            delete_patterns=["data/*", "sft/*", "shard_stats/*"],
            commit_message=(
                "Replace sample with full multi-turn Taste-S codec SFT dataset"
            ),
        ),
        args.max_retries,
    )
    print(f"Uploaded commit: {commit.commit_url}", flush=True)
    print(f"Dataset: https://huggingface.co/datasets/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
