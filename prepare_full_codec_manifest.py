#!/usr/bin/env python3
"""Select complete multi-turn records and build resumable extraction shard metadata."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


SAY_RE = re.compile(r"<SAY>.*?</SAY>", re.DOTALL)
TOOL_RESULT_RE = re.compile(r"<TOOL_RESULT>.*?</TOOL_RESULT>", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="tts_hub/data")
    parser.add_argument("--records-dir", default="tts_hub/records")
    parser.add_argument("--output-dir", default="full_codec_manifest")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_files = sorted(Path(args.data_dir).glob("*.parquet"))
    record_files = sorted(Path(args.records_dir).glob("*.parquet"))
    if not data_files or not record_files:
        raise FileNotFoundError("Input parquet shards are missing")

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} exists; pass --overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    flat_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for index, path in enumerate(data_files, start=1):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=8192, columns=["record_id", "accepted"]
        ):
            for record_id, accepted in zip(
                batch.column(0).to_pylist(),
                batch.column(1).to_pylist(),
                strict=True,
            ):
                flat_counts[record_id][0] += 1
                flat_counts[record_id][1] += bool(accepted)
        if index % 20 == 0 or index == len(data_files):
            print(f"Counted flat shards {index}/{len(data_files)}", flush=True)

    records = []
    audit = defaultdict(int)
    for path in record_files:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=1024, columns=["id", "msg", "num_spoken"]
        ):
            for row in batch.to_pylist():
                record_id = str(row["id"])
                message = row["msg"]
                num_spoken = int(row["num_spoken"])
                flat_total, accepted_total = flat_counts.get(record_id, (0, 0))
                say_count = len(SAY_RE.findall(message))
                tool_result_count = len(TOOL_RESULT_RE.findall(message))
                starts_with_say = bool(re.match(r"^\s*<SAY>", message))
                audit["records"] += 1
                audit["spoken_segments"] += num_spoken
                audit["starts_with_say"] += starts_with_say
                audit["has_tool_result"] += tool_result_count > 0
                audit["say_matches_metadata"] += say_count == num_spoken
                audit["flat_matches_metadata"] += flat_total == num_spoken
                audit["all_segments_accepted"] += (
                    flat_total == accepted_total == num_spoken
                )
                complete = (
                    num_spoken > 0
                    and starts_with_say
                    and tool_result_count > 0
                    and say_count == num_spoken
                    and flat_total == accepted_total == num_spoken
                )
                if complete:
                    records.append(
                        {
                            "record_id": record_id,
                            "num_spoken": num_spoken,
                            "assistant_turn_count": tool_result_count + 1,
                            "tool_result_count": tool_result_count,
                        }
                    )

    complete_ids = {row["record_id"] for row in records}
    shard_rows = []
    selected_duration = 0.0
    selected_segments = 0
    for index, path in enumerate(data_files):
        selected = 0
        duration = 0.0
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=8192,
            columns=["record_id", "accepted", "duration"],
        ):
            for record_id, accepted, seconds in zip(
                batch.column(0).to_pylist(),
                batch.column(1).to_pylist(),
                batch.column(2).to_pylist(),
                strict=True,
            ):
                if accepted and record_id in complete_ids:
                    selected += 1
                    duration += float(seconds)
        shard_rows.append(
            {
                "shard_index": index,
                "input_path": str(path.resolve()),
                "output_name": path.name,
                "selected_rows": selected,
                "duration_seconds": duration,
            }
        )
        selected_segments += selected
        selected_duration += duration
        if (index + 1) % 20 == 0 or index + 1 == len(data_files):
            print(f"Mapped extraction shards {index + 1}/{len(data_files)}", flush=True)

    expected_segments = sum(row["num_spoken"] for row in records)
    if selected_segments != expected_segments:
        raise RuntimeError(
            f"Manifest segment mismatch: {selected_segments} != {expected_segments}"
        )
    records.sort(key=lambda row: row["record_id"])
    pq.write_table(
        pa.Table.from_pylist(records),
        output_dir / "records.parquet",
        compression="zstd",
    )
    (output_dir / "shards.json").write_text(
        json.dumps(shard_rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    stats = {
        **dict(audit),
        "complete_records": len(records),
        "selected_segments": selected_segments,
        "selected_hours": selected_duration / 3600.0,
        "data_shards": len(data_files),
        "record_shards": len(record_files),
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved full manifest to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
