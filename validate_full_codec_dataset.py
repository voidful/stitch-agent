#!/usr/bin/env python3
"""Validate local full codec dataset shards and training invariants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from build_multiturn_codec_sft_full import (
    MAX_CONTEXT_LENGTH,
    RICH_SCHEMA,
    SFT_SCHEMA,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="gemma4_e2b_codec_multiturn_full")
    parser.add_argument("--expected-dialogues", type=int, default=37362)
    parser.add_argument("--expected-speech-segments", type=int, default=229434)
    return parser.parse_args()


def schema_equal(actual: pa.Schema, expected: pa.Schema) -> bool:
    return actual.remove_metadata().equals(expected.remove_metadata())


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_dir).expanduser().resolve()
    data_files = sorted((root / "data").glob("train-*.parquet"))
    sft_files = sorted((root / "sft").glob("train-*.parquet"))
    if not data_files or [path.name for path in data_files] != [
        path.name for path in sft_files
    ]:
        raise RuntimeError("Default and SFT shard sets do not match")

    totals = {
        "dialogues": 0,
        "speech_segments": 0,
        "codec_tokens": 0,
        "text_frames": 0,
        "input_tokens": 0,
    }
    min_length = None
    max_length = 0
    for position, (data_path, sft_path) in enumerate(
        zip(data_files, sft_files, strict=True), start=1
    ):
        data_parquet = pq.ParquetFile(data_path)
        sft_parquet = pq.ParquetFile(sft_path)
        if not schema_equal(data_parquet.schema_arrow, RICH_SCHEMA):
            raise RuntimeError(f"Unexpected rich schema: {data_path}")
        if not schema_equal(sft_parquet.schema_arrow, SFT_SCHEMA):
            raise RuntimeError(f"Unexpected SFT schema: {sft_path}")
        if data_parquet.metadata.num_rows != sft_parquet.metadata.num_rows:
            raise RuntimeError(f"Row mismatch: {data_path.name}")

        columns = [
            "messages",
            "rendered_chat",
            "input_ids",
            "labels",
            "length",
            "speech_segment_count",
            "text_frame_count",
            "codec_token_count",
        ]
        for batch in data_parquet.iter_batches(batch_size=32, columns=columns):
            for row in batch.to_pylist():
                if len(row["input_ids"]) != row["length"] or len(row["labels"]) != row["length"]:
                    raise RuntimeError("Training tensor length mismatch")
                if row["length"] > MAX_CONTEXT_LENGTH:
                    raise RuntimeError("Training sequence exceeds model context length")
                if not next(
                    message["content"]
                    for message in row["messages"]
                    if message["role"] == "assistant"
                ).startswith("<SAY>"):
                    raise RuntimeError("First assistant output does not start with SAY")
                if "<|audio>" in row["rendered_chat"] or "<audio|>" in row["rendered_chat"]:
                    raise RuntimeError("Native audio tag found")
                if any(
                    label != -100 and label != token_id
                    for token_id, label in zip(
                        row["input_ids"], row["labels"], strict=True
                    )
                ):
                    raise RuntimeError("Invalid causal labels")
                totals["dialogues"] += 1
                totals["speech_segments"] += row["speech_segment_count"]
                totals["codec_tokens"] += row["codec_token_count"]
                totals["text_frames"] += row["text_frame_count"]
                totals["input_tokens"] += row["length"]
                min_length = (
                    row["length"]
                    if min_length is None
                    else min(min_length, row["length"])
                )
                max_length = max(max_length, row["length"])
        if position % 20 == 0 or position == len(data_files):
            print(
                f"Validated shards {position}/{len(data_files)} "
                f"dialogues={totals['dialogues']:,}",
                flush=True,
            )

    stats = json.loads((root / "stats.json").read_text())
    if totals["dialogues"] != args.expected_dialogues:
        raise RuntimeError(f"Unexpected dialogue count: {totals['dialogues']}")
    if totals["speech_segments"] != args.expected_speech_segments:
        raise RuntimeError(
            f"Unexpected speech segment count: {totals['speech_segments']}"
        )
    for key, value in totals.items():
        if int(stats[key]) != value:
            raise RuntimeError(f"stats.json mismatch for {key}: {stats[key]} != {value}")
    if stats["min_length"] != min_length or stats["max_length"] != max_length:
        raise RuntimeError("Sequence length statistics do not match")
    print(json.dumps(totals, ensure_ascii=False, indent=2), flush=True)
    print(f"Sequence length: {min_length:,} to {max_length:,}", flush=True)
    print("VALIDATION PASSED", flush=True)


if __name__ == "__main__":
    main()
