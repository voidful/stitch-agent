#!/usr/bin/env python3
"""Resumable multi-GPU worker for full Taste-S codec extraction."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from extract_taste_codec_sample import encode_rows, load_encoder


OUTPUT_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("seg_index", pa.int32()),
        ("text", pa.string()),
        ("text_token_ids", pa.list_(pa.int32())),
        ("codec_indices", pa.list_(pa.list_(pa.int32()))),
        ("codec_num_frames", pa.int32()),
        ("codec_num_codebooks", pa.int32()),
        ("codec_codebook_size", pa.int32()),
        ("codec_model", pa.string()),
        ("text_tokenizer", pa.string()),
        ("codec_conditioning", pa.string()),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", default="full_codec_manifest")
    parser.add_argument("--model-dir", default="taste-s-en-zhtw-small-gemma4")
    parser.add_argument("--text-tokenizer", default="gemma4_e2b_base")
    parser.add_argument("--output-dir", default="taste_codec_full_shards")
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--feature-workers", type=int, default=8)
    parser.add_argument("--only-shard", default="")
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_complete_ids(manifest_dir: Path) -> set[str]:
    table = pq.read_table(manifest_dir / "records.parquet", columns=["record_id"])
    return set(table.column(0).to_pylist())


def load_selected_rows(path: Path, complete_ids: set[str]) -> list[dict]:
    columns = [
        "audio",
        "text",
        "record_id",
        "seg_index",
        "source",
        "cer",
        "accepted",
        "duration",
        "lufs_after",
        "speaker",
    ]
    rows = []
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=128, columns=columns):
        for row in batch.to_pylist():
            if row["accepted"] and row["record_id"] in complete_ids:
                rows.append(row)
    return rows


def slim_rows(rows: list[dict]) -> list[dict]:
    keys = OUTPUT_SCHEMA.names
    return [{key: row[key] for key in keys} for row in rows]


def valid_existing_output(path: Path, expected_rows: int) -> bool:
    if not path.is_file():
        return False
    try:
        parquet = pq.ParquetFile(path)
        return (
            parquet.metadata.num_rows == expected_rows
            and parquet.schema_arrow.equals(OUTPUT_SCHEMA)
        )
    except Exception:
        return False


def main() -> None:
    args = parse_args()
    if not 0 <= args.worker_id < args.num_workers:
        raise ValueError("--worker-id must be in [0, num-workers)")
    if args.batch_size <= 0 or args.feature_workers < 0:
        raise ValueError("--batch-size must be positive and --feature-workers non-negative")
    manifest_dir = Path(args.manifest_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_specs = json.loads((manifest_dir / "shards.json").read_text())
    shard_specs = [spec for spec in shard_specs if spec["selected_rows"] > 0]
    if args.only_shard:
        shard_specs = [
            spec for spec in shard_specs if spec["output_name"] == args.only_shard
        ]
        if len(shard_specs) != 1:
            raise ValueError(f"Could not uniquely select shard {args.only_shard!r}")
    else:
        shard_specs = [
            spec
            for position, spec in enumerate(shard_specs)
            if position % args.num_workers == args.worker_id
        ]
    if args.max_shards:
        shard_specs = shard_specs[: args.max_shards]
    if not shard_specs:
        print(f"Worker {args.worker_id}: no shards assigned", flush=True)
        return

    complete_ids = load_complete_ids(manifest_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.text_tokenizer, use_fast=True)
    if len(tokenizer) != 262_144:
        raise RuntimeError(f"Expected base vocabulary 262144, got {len(tokenizer)}")
    device = torch.device(args.device)
    encoder = load_encoder(Path(args.model_dir).expanduser().resolve(), device)
    from taste.utils.whisper_frontend import WhisperFrontend

    frontend = WhisperFrontend(
        whisper_model="cool-whisper", n_mels=80, do_pad_trim=True
    )
    worker_start = time.monotonic()
    completed_rows = 0
    completed_shards = 0
    for position, spec in enumerate(shard_specs, start=1):
        input_path = Path(spec["input_path"])
        output_path = output_dir / spec["output_name"]
        expected_rows = int(spec["selected_rows"])
        if not args.overwrite and valid_existing_output(output_path, expected_rows):
            completed_rows += expected_rows
            completed_shards += 1
            print(
                f"worker={args.worker_id} skip {output_path.name} rows={expected_rows}",
                flush=True,
            )
            continue
        rows = load_selected_rows(input_path, complete_ids)
        if len(rows) != expected_rows:
            raise RuntimeError(
                f"{input_path.name}: loaded {len(rows)}, expected {expected_rows}"
            )
        started = time.monotonic()
        encoded = encode_rows(
            rows,
            encoder,
            tokenizer,
            device,
            args.batch_size,
            frontend=frontend,
            empty_cache_each_batch=False,
            progress_prefix=f"worker={args.worker_id} {input_path.name} ",
            progress_every_batches=25,
            feature_workers=args.feature_workers,
        )
        table = pa.Table.from_pylist(slim_rows(encoded), schema=OUTPUT_SCHEMA)
        temp_path = output_path.with_suffix(".parquet.tmp")
        pq.write_table(
            table,
            temp_path,
            compression="zstd",
            compression_level=3,
            row_group_size=512,
        )
        os.replace(temp_path, output_path)
        elapsed = time.monotonic() - started
        completed_rows += expected_rows
        completed_shards += 1
        print(
            f"worker={args.worker_id} done {position}/{len(shard_specs)} "
            f"{output_path.name} rows={expected_rows} seconds={elapsed:.2f} "
            f"clips_per_second={expected_rows / elapsed:.2f}",
            flush=True,
        )
        del rows, encoded, table
    elapsed = time.monotonic() - worker_start
    print(
        f"worker={args.worker_id} COMPLETE shards={completed_shards} "
        f"rows={completed_rows} seconds={elapsed:.2f} "
        f"clips_per_second={completed_rows / elapsed:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
