#!/usr/bin/env python3
"""Bound codec-SFT sequence length while preserving every supervised target once."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


SCHEMA = pa.schema(
    [
        ("input_ids", pa.list_(pa.int32())),
        ("labels", pa.list_(pa.int32())),
        ("length", pa.int32()),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="gemma4_e2b_codec_multiturn_full/sft")
    parser.add_argument("--output", default="gemma4_codec_sft_windows_24576")
    parser.add_argument("--max-length", type=int, default=24_576)
    parser.add_argument("--overlap", type=int, default=4_096)
    parser.add_argument("--max-prefix", type=int, default=4_096)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def supervised_count(labels: list[int]) -> int:
    return sum(label != -100 for label in labels[1:])


def split_record(
    input_ids: list[int],
    labels: list[int],
    max_length: int,
    overlap: int,
    max_prefix: int,
) -> list[dict]:
    if len(input_ids) != len(labels):
        raise ValueError("input_ids and labels have different lengths")
    if len(input_ids) <= max_length:
        return [{"input_ids": input_ids, "labels": labels, "length": len(input_ids)}]

    first_supervised = next(
        (index for index, label in enumerate(labels) if label != -100),
        len(labels),
    )
    prefix_length = min(first_supervised, max_prefix)
    body_capacity = max_length - prefix_length
    if body_capacity <= overlap:
        raise ValueError("max_length must exceed max_prefix + overlap")

    windows = [
        {
            "input_ids": input_ids[:max_length],
            "labels": labels[:max_length],
            "length": max_length,
        }
    ]
    next_position = max_length
    while next_position < len(input_ids):
        context_start = max(prefix_length, next_position - overlap)
        end = min(len(input_ids), context_start + body_capacity)
        if end <= next_position:
            raise RuntimeError("Windowing made no forward progress")

        context_length = next_position - context_start
        window_ids = input_ids[:prefix_length] + input_ids[context_start:end]
        window_labels = [-100] * prefix_length + labels[context_start:end]
        for index in range(prefix_length, prefix_length + context_length):
            window_labels[index] = -100

        if supervised_count(window_labels):
            windows.append(
                {
                    "input_ids": window_ids,
                    "labels": window_labels,
                    "length": len(window_ids),
                }
            )
        next_position = end

    expected = supervised_count(labels)
    actual = sum(supervised_count(window["labels"]) for window in windows)
    if actual != expected:
        raise RuntimeError(f"Supervised-token mismatch after windowing: {actual} != {expected}")
    return windows


def main() -> None:
    args = parse_args()
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    staging = output.with_name(f".{output.name}.tmp")
    files = sorted(source.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet shards under {source}")
    if args.max_length <= args.max_prefix + args.overlap:
        raise ValueError("max-length must exceed max-prefix + overlap")

    for path in (output, staging):
        if not path.exists():
            continue
        if not args.overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
        shutil.rmtree(path)
    staging.mkdir(parents=True)

    stats = {
        "original_rows": 0,
        "window_rows": 0,
        "split_rows": 0,
        "original_input_tokens": 0,
        "window_input_tokens": 0,
        "original_supervised_tokens": 0,
        "window_supervised_tokens": 0,
        "max_original_length": 0,
        "max_window_length": 0,
        "max_prompt_prefix": 0,
        "max_length": args.max_length,
        "overlap": args.overlap,
        "max_prefix": args.max_prefix,
    }

    try:
        for shard_index, path in enumerate(files):
            table = pq.ParquetFile(path).read(columns=["input_ids", "labels", "length"])
            output_rows = []
            for record in table.to_pylist():
                input_ids = record["input_ids"]
                labels = record["labels"]
                original_supervised = supervised_count(labels)
                first_supervised = next(
                    (index for index, label in enumerate(labels) if label != -100),
                    len(labels),
                )
                windows = split_record(
                    input_ids,
                    labels,
                    args.max_length,
                    args.overlap,
                    args.max_prefix,
                )
                if len(windows) > 1:
                    stats["split_rows"] += 1
                output_rows.extend(windows)
                stats["original_rows"] += 1
                stats["window_rows"] += len(windows)
                stats["original_input_tokens"] += len(input_ids)
                stats["window_input_tokens"] += sum(window["length"] for window in windows)
                stats["original_supervised_tokens"] += original_supervised
                stats["window_supervised_tokens"] += sum(
                    supervised_count(window["labels"]) for window in windows
                )
                stats["max_original_length"] = max(stats["max_original_length"], len(input_ids))
                stats["max_window_length"] = max(
                    stats["max_window_length"],
                    *(window["length"] for window in windows),
                )
                stats["max_prompt_prefix"] = max(stats["max_prompt_prefix"], first_supervised)

            output_table = pa.Table.from_pylist(output_rows, schema=SCHEMA)
            pq.write_table(
                output_table,
                staging / path.name,
                compression="zstd",
                use_dictionary=False,
                write_statistics=True,
            )
            print(
                f"[{shard_index + 1}/{len(files)}] {path.name}: "
                f"{len(table):,} -> {len(output_rows):,}",
                flush=True,
            )

        if stats["original_supervised_tokens"] != stats["window_supervised_tokens"]:
            raise RuntimeError("Global supervised-token count changed during windowing")
        (staging / "stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staging.rename(output)
    except Exception:
        print(f"Windowing failed; partial output remains at {staging}", flush=True)
        raise

    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved windowed SFT data to {output}", flush=True)


if __name__ == "__main__":
    main()
