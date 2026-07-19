#!/usr/bin/env python3
"""Extract Taste-S codes for every spoken segment in selected dialogue records."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from extract_taste_codec_sample import (
    build_dataset,
    encode_rows,
    load_encoder,
)


SAY_RE = re.compile(r"<SAY>(.*?)</SAY>", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-glob", default="tts_hub/records/train-*.parquet")
    parser.add_argument("--record-ids", default="multiturn_record_ids_10.json")
    parser.add_argument("--model-dir", default="taste-s-en-zhtw-small-gemma4")
    parser.add_argument("--text-tokenizer", default="gemma4_e2b_base")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", default="taste_codec_multiturn_10")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def load_record_ids(path: Path) -> list[str]:
    record_ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record_ids, list) or not record_ids:
        raise ValueError(f"Expected a non-empty JSON list in {path}")
    record_ids = [str(record_id) for record_id in record_ids]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Record IDs must be unique")
    return record_ids


def load_records(pattern: str, record_ids: list[str]) -> dict[str, dict]:
    paths = sorted(Path().glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No record shards matched {pattern!r}")
    wanted = set(record_ids)
    records: dict[str, dict] = {}
    columns = ["id", "msg", "spoken", "source", "speaker"]
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=128, columns=columns):
            for row in batch.to_pylist():
                record_id = str(row["id"])
                if record_id in wanted:
                    records[record_id] = row
        if len(records) == len(wanted):
            break
    missing = wanted - records.keys()
    if missing:
        raise KeyError(f"Missing records: {', '.join(sorted(missing))}")
    return records


def flatten_spoken_rows(records: dict[str, dict], record_ids: list[str]) -> list[dict]:
    rows: list[dict] = []
    for record_id in record_ids:
        record = records[record_id]
        say_texts = [match.strip() for match in SAY_RE.findall(record["msg"])]
        spoken = sorted(record["spoken"] or [], key=lambda item: item["seg_index"])
        if len(say_texts) != len(spoken):
            raise RuntimeError(
                f"{record_id}: {len(say_texts)} SAY tags != {len(spoken)} spoken rows"
            )
        for say_text, segment in zip(say_texts, spoken, strict=True):
            if not segment["accepted"]:
                raise RuntimeError(
                    f"{record_id} segment {segment['seg_index']} was not accepted"
                )
            if normalize_text(say_text) != normalize_text(segment["text"]):
                raise RuntimeError(
                    f"{record_id} segment {segment['seg_index']} text mismatch"
                )
            audio = segment.get("audio") or {}
            if not audio.get("bytes"):
                raise RuntimeError(
                    f"{record_id} segment {segment['seg_index']} has no audio bytes"
                )
            rows.append(
                {
                    "audio": audio,
                    "text": segment["text"],
                    "record_id": record_id,
                    "seg_index": int(segment["seg_index"]),
                    "source": record["source"],
                    "cer": float(segment["cer"]),
                    "accepted": True,
                    "duration": float(segment["duration"]),
                    "lufs_after": float(segment["lufs_after"]),
                    "speaker": record["speaker"],
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    record_ids = load_record_ids(Path(args.record_ids))
    records = load_records(args.records_glob, record_ids)
    rows = flatten_spoken_rows(records, record_ids)
    print(
        f"Selected {len(record_ids)} dialogues with {len(rows)} spoken segments",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.text_tokenizer, use_fast=True)
    if len(tokenizer) != 262_144:
        raise RuntimeError(f"Expected Gemma base vocabulary 262144, got {len(tokenizer)}")
    encoder = load_encoder(Path(args.model_dir).expanduser().resolve(), device)
    encoded_rows = encode_rows(rows, encoder, tokenizer, device, args.batch_size)
    dataset = build_dataset(encoded_rows)

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    dataset.save_to_disk(output_dir)
    print(dataset, flush=True)
    print(f"Saved all dialogue codec segments to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
