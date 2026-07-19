#!/usr/bin/env python3
"""Build sharded Gemma E2B multi-turn SFT data from full Taste-S codec output."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from build_interleaved_codec_chat import load_codec_metadata
from build_multiturn_codec_sft import SYSTEM_PROMPT


SAY_RE = re.compile(r"<SAY>(.*?)</SAY>", re.DOTALL)
TOOL_RESULT_RE = re.compile(r"<TOOL_RESULT>.*?</TOOL_RESULT>", re.DOTALL)
MODEL_TURN_RE = re.compile(r"<\|turn>model\n(.*?)<turn\|>\n", re.DOTALL)
SPEECH_MARKER = "<p_6560>"
CHAT_MARKER = "<p_6559>"
MAX_CONTEXT_LENGTH = 131_072

MESSAGE_TYPE = pa.struct([("role", pa.string()), ("content", pa.string())])
SPEECH_SEGMENT_TYPE = pa.struct(
    [
        ("seg_index", pa.int32()),
        ("text", pa.string()),
        ("text_token_count", pa.int32()),
        ("codec_token_count", pa.int32()),
        ("assistant_content_token_count", pa.int32()),
    ]
)
RICH_SCHEMA = pa.schema(
    [
        ("conversation_id", pa.string()),
        ("source", pa.string()),
        ("speaker", pa.string()),
        ("messages", pa.list_(MESSAGE_TYPE)),
        ("rendered_chat", pa.string()),
        ("input_ids", pa.list_(pa.int32())),
        ("labels", pa.list_(pa.int32())),
        ("length", pa.int32()),
        ("message_count", pa.int32()),
        ("assistant_turn_count", pa.int32()),
        ("tool_result_turn_count", pa.int32()),
        ("speech_segment_count", pa.int32()),
        ("text_frame_count", pa.int32()),
        ("codec_token_count", pa.int32()),
        ("supervised_token_count", pa.int32()),
        ("speech_segments", pa.list_(SPEECH_SEGMENT_TYPE)),
        ("tokenizer_base", pa.string()),
        ("expanded_vocab_size", pa.int32()),
        ("format", pa.string()),
    ]
)
SFT_SCHEMA = pa.schema(
    [
        ("input_ids", pa.list_(pa.int32())),
        ("labels", pa.list_(pa.int32())),
        ("length", pa.int32()),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-dir", default="tts_hub/records")
    parser.add_argument("--manifest-dir", default="full_codec_manifest")
    parser.add_argument("--codec-dir", default="taste_codec_full_shards")
    parser.add_argument("--tokenizer", default="gemma4_e2b_taste_codec")
    parser.add_argument("--output-dir", default="gemma4_e2b_codec_multiturn_full")
    parser.add_argument("--roundtrip-every", type=int, default=1000)
    parser.add_argument("--max-record-shards", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def load_selected_ids(manifest_dir: Path) -> set[str]:
    table = pq.read_table(manifest_dir / "records.parquet", columns=["record_id"])
    return set(table.column(0).to_pylist())


def load_codec_rows(codec_dir: Path) -> dict[str, dict[int, dict]]:
    paths = sorted(codec_dir.glob("train-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No codec shards found under {codec_dir}")
    columns = [
        "record_id",
        "seg_index",
        "text",
        "text_token_ids",
        "codec_indices",
        "codec_num_frames",
        "codec_num_codebooks",
        "codec_codebook_size",
    ]
    by_record: dict[str, dict[int, dict]] = defaultdict(dict)
    total = 0
    for position, path in enumerate(paths, start=1):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=512, columns=columns):
            for row in batch.to_pylist():
                record_id = str(row["record_id"])
                seg_index = int(row["seg_index"])
                if seg_index in by_record[record_id]:
                    raise RuntimeError(f"Duplicate codec row: {record_id}/{seg_index}")
                by_record[record_id][seg_index] = row
                total += 1
        if position % 20 == 0 or position == len(paths):
            print(f"Loaded codec shards {position}/{len(paths)} rows={total:,}", flush=True)
    return dict(by_record)


def interleave_segment(
    row: dict,
    tokenizer,
    metadata: dict,
) -> tuple[str, list[int], dict]:
    text_ids = [int(value) for value in row["text_token_ids"]]
    codec_indices = row["codec_indices"]
    if len(text_ids) != len(codec_indices):
        raise RuntimeError(
            f"{row['record_id']}/{row['seg_index']}: text/codec frame mismatch"
        )
    expected_text_ids = tokenizer.encode(
        " " + row["text"].strip(), add_special_tokens=False
    )
    if expected_text_ids != text_ids:
        raise RuntimeError(
            f"{row['record_id']}/{row['seg_index']}: E2B text alignment changed"
        )

    interleaved_ids: list[int] = []
    base = metadata["base_vocab_size"]
    codebook_size = metadata["codebook_size"]
    num_codebooks = metadata["num_codebooks"]
    for text_id, frame in zip(text_ids, codec_indices, strict=True):
        if len(frame) != num_codebooks:
            raise RuntimeError(
                f"{row['record_id']}/{row['seg_index']}: expected 16 codebooks"
            )
        interleaved_ids.append(text_id)
        for codebook_index, value in enumerate(frame):
            code = int(value)
            if not 0 <= code < codebook_size:
                raise RuntimeError(
                    f"{row['record_id']}/{row['seg_index']}: codec {code} out of range"
                )
            interleaved_ids.append(base + codebook_index * codebook_size + code)

    content = tokenizer.decode(
        interleaved_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    segment = {
        "seg_index": int(row["seg_index"]),
        "text": str(row["text"]),
        "text_token_count": len(text_ids),
        "codec_token_count": len(text_ids) * num_codebooks,
        "assistant_content_token_count": len(interleaved_ids),
    }
    return content, interleaved_ids, segment


def replace_markers(
    token_ids: list[int], marker_id: int, replacements: list[list[int]], context: str
) -> list[int]:
    output: list[int] = []
    replacement_index = 0
    for token_id in token_ids:
        if token_id == marker_id:
            if replacement_index >= len(replacements):
                raise RuntimeError(f"{context}: too many placeholder tokens")
            output.extend(replacements[replacement_index])
            replacement_index += 1
        else:
            output.append(int(token_id))
    if replacement_index != len(replacements):
        raise RuntimeError(
            f"{context}: replaced {replacement_index}/{len(replacements)} placeholders"
        )
    return output


def build_assistant_content(
    raw_content: str,
    segment_rows: list[dict],
    tokenizer,
    metadata: dict,
) -> tuple[str, list[int], list[dict]]:
    raw_content = raw_content.strip()
    if not raw_content:
        raise RuntimeError("Empty assistant content")
    if SPEECH_MARKER in raw_content:
        raise RuntimeError("Speech placeholder occurs in source content")
    say_matches = list(SAY_RE.finditer(raw_content))
    if len(say_matches) != len(segment_rows):
        raise RuntimeError(
            f"Assistant content has {len(say_matches)} SAY blocks but "
            f"{len(segment_rows)} codec segments"
        )

    placeholder_parts: list[str] = []
    output_parts: list[str] = []
    replacements: list[list[int]] = []
    speech_segments: list[dict] = []
    cursor = 0
    for match, row in zip(say_matches, segment_rows, strict=True):
        if normalize_text(match.group(1)) != normalize_text(str(row["text"])):
            raise RuntimeError(
                f"{row['record_id']}/{row['seg_index']}: SAY text mismatch"
            )
        prefix = raw_content[cursor : match.start()]
        content, interleaved_ids, segment = interleave_segment(
            row, tokenizer, metadata
        )
        placeholder_parts.extend([prefix, "<SAY>", SPEECH_MARKER, "</SAY>"])
        output_parts.extend([prefix, "<SAY>", content, "</SAY>"])
        replacements.append(interleaved_ids)
        speech_segments.append(segment)
        cursor = match.end()
    placeholder_parts.append(raw_content[cursor:])
    output_parts.append(raw_content[cursor:])

    placeholder_content = "".join(placeholder_parts)
    output_content = "".join(output_parts)
    placeholder_ids = tokenizer.encode(
        placeholder_content, add_special_tokens=False
    )
    marker_id = tokenizer.convert_tokens_to_ids(SPEECH_MARKER)
    content_ids = replace_markers(
        placeholder_ids, marker_id, replacements, "assistant speech"
    )
    return output_content, content_ids, speech_segments


def split_source_turns(message: str) -> tuple[list[str], list[str]]:
    assistant_turns: list[str] = []
    tool_results: list[str] = []
    cursor = 0
    for match in TOOL_RESULT_RE.finditer(message):
        assistant_content = message[cursor : match.start()].strip()
        if not assistant_content:
            raise RuntimeError("Empty assistant turn before TOOL_RESULT")
        assistant_turns.append(assistant_content)
        tool_results.append(match.group(0).strip())
        cursor = match.end()
    final_content = message[cursor:].strip()
    if not final_content:
        raise RuntimeError("Empty final assistant turn")
    assistant_turns.append(final_content)
    if not tool_results:
        raise RuntimeError("Dialogue is not multi-turn")
    return assistant_turns, tool_results


def build_rendered_and_labels(
    messages: list[dict],
    assistant_content_ids: list[list[int]],
    tokenizer,
) -> tuple[str, list[int], list[int]]:
    if any(
        CHAT_MARKER in message["content"]
        for message in messages
        if message["role"] != "assistant"
    ):
        raise RuntimeError("Chat placeholder occurs outside assistant content")
    placeholder_messages = [
        {
            "role": message["role"],
            "content": CHAT_MARKER if message["role"] == "assistant" else message["content"],
        }
        for message in messages
    ]
    placeholder_rendered = tokenizer.apply_chat_template(
        placeholder_messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    encoding = tokenizer(
        placeholder_rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    placeholder_ids = [int(value) for value in encoding["input_ids"]]
    offsets = list(encoding["offset_mapping"])
    assistant_spans = [
        (match.start(1), match.end())
        for match in MODEL_TURN_RE.finditer(placeholder_rendered)
    ]
    if len(assistant_spans) != len(assistant_content_ids):
        raise RuntimeError(
            f"Rendered {len(assistant_spans)} assistant spans, expected "
            f"{len(assistant_content_ids)}"
        )

    base_labels: list[int] = []
    for token_id, (start, end) in zip(placeholder_ids, offsets, strict=True):
        supervised = start != end and any(
            start < span_end and end > span_start
            for span_start, span_end in assistant_spans
        )
        base_labels.append(token_id if supervised else -100)

    marker_id = tokenizer.convert_tokens_to_ids(CHAT_MARKER)
    input_ids: list[int] = []
    labels: list[int] = []
    replacement_index = 0
    for token_id, label in zip(placeholder_ids, base_labels, strict=True):
        if token_id == marker_id:
            if replacement_index >= len(assistant_content_ids) or label == -100:
                raise RuntimeError("Invalid assistant chat placeholder")
            replacement = assistant_content_ids[replacement_index]
            input_ids.extend(replacement)
            labels.extend(replacement)
            replacement_index += 1
        else:
            input_ids.append(token_id)
            labels.append(label)
    if replacement_index != len(assistant_content_ids):
        raise RuntimeError("Not all assistant chat placeholders were replaced")

    rendered_parts = placeholder_rendered.split(CHAT_MARKER)
    assistant_contents = [
        message["content"] for message in messages if message["role"] == "assistant"
    ]
    if len(rendered_parts) != len(assistant_contents) + 1:
        raise RuntimeError("Rendered chat placeholder count mismatch")
    rendered = rendered_parts[0]
    for content, suffix in zip(assistant_contents, rendered_parts[1:], strict=True):
        rendered += content + suffix
    return rendered, input_ids, labels


def build_row(
    record: dict,
    codec_rows: dict[int, dict],
    tokenizer,
    metadata: dict,
    validate_roundtrip: bool,
) -> dict:
    record_id = str(record["id"])
    ordered_codec_rows = [codec_rows[index] for index in sorted(codec_rows)]
    assistant_raw, tool_results = split_source_turns(str(record["msg"]))
    say_counts = [len(SAY_RE.findall(content)) for content in assistant_raw]
    if sum(say_counts) != len(ordered_codec_rows):
        raise RuntimeError(
            f"{record_id}: {sum(say_counts)} SAY blocks != "
            f"{len(ordered_codec_rows)} codec rows"
        )

    tools = record["available_tools"]
    tools_text = tools if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False)
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT + "\n\n可用工具：\n" + tools_text,
        },
        {"role": "user", "content": str(record["user"]).strip()},
    ]
    assistant_ids: list[list[int]] = []
    speech_segments: list[dict] = []
    segment_cursor = 0
    for turn_index, raw_content in enumerate(assistant_raw):
        count = say_counts[turn_index]
        segment_rows = ordered_codec_rows[segment_cursor : segment_cursor + count]
        content, content_ids, segments = build_assistant_content(
            raw_content, segment_rows, tokenizer, metadata
        )
        messages.append({"role": "assistant", "content": content})
        assistant_ids.append(content_ids)
        speech_segments.extend(segments)
        segment_cursor += count
        if turn_index < len(tool_results):
            messages.append({"role": "user", "content": tool_results[turn_index]})

    first_assistant = next(
        message for message in messages if message["role"] == "assistant"
    )
    if not first_assistant["content"].startswith("<SAY>"):
        raise RuntimeError(f"{record_id}: first assistant output does not start with SAY")
    if any(
        tag in message["content"]
        for message in messages
        for tag in ("<|audio>", "<audio|>")
    ):
        raise RuntimeError(f"{record_id}: native audio tag found")

    rendered, input_ids, labels = build_rendered_and_labels(
        messages, assistant_ids, tokenizer
    )
    expected_codec_tokens = sum(
        segment["codec_token_count"] for segment in speech_segments
    )
    codec_offset = metadata["base_vocab_size"]
    codec_tokens = sum(token_id >= codec_offset for token_id in input_ids)
    supervised_codec_tokens = sum(
        label >= codec_offset for label in labels if label != -100
    )
    if codec_tokens != expected_codec_tokens or supervised_codec_tokens != expected_codec_tokens:
        raise RuntimeError(
            f"{record_id}: codec supervision {codec_tokens}/"
            f"{supervised_codec_tokens}/{expected_codec_tokens}"
        )
    if len(input_ids) != len(labels):
        raise RuntimeError(f"{record_id}: input/label length mismatch")
    if len(input_ids) > MAX_CONTEXT_LENGTH:
        raise RuntimeError(
            f"{record_id}: sequence length {len(input_ids)} exceeds "
            f"{MAX_CONTEXT_LENGTH}"
        )
    if any(
        label != -100 and label != token_id
        for token_id, label in zip(input_ids, labels, strict=True)
    ):
        raise RuntimeError(f"{record_id}: invalid causal labels")
    if not all(0 <= token_id < metadata["expanded_vocab_size"] for token_id in input_ids):
        raise RuntimeError(f"{record_id}: token outside expanded vocabulary")
    if validate_roundtrip:
        roundtrip_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if roundtrip_ids != input_ids:
            raise RuntimeError(f"{record_id}: direct token assembly failed round trip")

    assistant_turn_count = len(assistant_raw)
    return {
        "conversation_id": record_id,
        "source": str(record["source"]),
        "speaker": str(record["speaker"]),
        "messages": messages,
        "rendered_chat": rendered,
        "input_ids": input_ids,
        "labels": labels,
        "length": len(input_ids),
        "message_count": len(messages),
        "assistant_turn_count": assistant_turn_count,
        "tool_result_turn_count": len(tool_results),
        "speech_segment_count": len(speech_segments),
        "text_frame_count": sum(
            segment["text_token_count"] for segment in speech_segments
        ),
        "codec_token_count": expected_codec_tokens,
        "supervised_token_count": sum(label != -100 for label in labels),
        "speech_segments": speech_segments,
        "tokenizer_base": "google/gemma-4-E2B",
        "expanded_vocab_size": metadata["expanded_vocab_size"],
        "format": "taste_s_fsq_interleaved_multiturn_v3",
    }


def row_stats(row: dict) -> dict[str, int]:
    return {
        "dialogues": 1,
        "assistant_turns": row["assistant_turn_count"],
        "tool_result_turns": row["tool_result_turn_count"],
        "speech_segments": row["speech_segment_count"],
        "text_frames": row["text_frame_count"],
        "codec_tokens": row["codec_token_count"],
        "input_tokens": row["length"],
        "supervised_tokens": row["supervised_token_count"],
        "min_length": row["length"],
        "max_length": row["length"],
        "min_assistant_turns": row["assistant_turn_count"],
        "max_assistant_turns": row["assistant_turn_count"],
    }


def combine_stats(stats_rows: list[dict]) -> dict[str, int]:
    stats_rows = [item for item in stats_rows if item]
    if not stats_rows:
        return {}
    result = {
        key: 0
        for key in (
            "dialogues",
            "assistant_turns",
            "tool_result_turns",
            "speech_segments",
            "text_frames",
            "codec_tokens",
            "input_tokens",
            "supervised_tokens",
        )
    }
    result.update(
        {
            "min_length": min(item["min_length"] for item in stats_rows),
            "max_length": max(item["max_length"] for item in stats_rows),
            "min_assistant_turns": min(
                item["min_assistant_turns"] for item in stats_rows
            ),
            "max_assistant_turns": max(
                item["max_assistant_turns"] for item in stats_rows
            ),
        }
    )
    for item in stats_rows:
        for key in (
            "dialogues",
            "assistant_turns",
            "tool_result_turns",
            "speech_segments",
            "text_frames",
            "codec_tokens",
            "input_tokens",
            "supervised_tokens",
        ):
            result[key] += int(item[key])
    return result


def write_parquet_atomic(table: pa.Table, path: Path, row_group_size: int) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(
        table,
        temporary,
        compression="zstd",
        compression_level=3,
        use_dictionary=True,
        row_group_size=row_group_size,
    )
    os.replace(temporary, path)


def write_card(path: Path, stats: dict, source_stats: dict) -> None:
    card = f"""---
language:
- zh
task_categories:
- text-generation
pretty_name: Gemma 4 E2B Taste-S Multi-turn Codec SFT
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
- config_name: sft
  data_files:
  - split: train
    path: sft/train-*.parquet
---

# Gemma 4 E2B Taste-S multi-turn codec SFT

This dataset contains {stats['dialogues']:,} complete Traditional Chinese agent
dialogues selected from `voidful/agent-sft-stitch-zh-tts`. It covers
{stats['speech_segments']:,} synthesized speech segments, approximately
{source_stats['selected_hours']:.1f} hours of audio before codec extraction.

Every assistant speech segment is represented without Gemma native audio tags:

```text
<SAY> text_token <a_code> <b_code> ... <p_code> ... </SAY>
```

The first assistant output starts immediately with `<SAY>`.
`[SOPR]...[EOPR]` is model reasoning, `<TOOL_CALL>` is supervised model output,
and each `<TOOL_RESULT>` is an environment-provided user turn. System, original
user, and tool-result tokens are masked with `-100`; all assistant outputs and
turn endings are supervised.

## Configurations

- `default`: full `messages`, rendered chat, tensors, provenance, and statistics.
- `sft`: only `input_ids`, `labels`, and `length`, ready for causal-LM collation.

```python
from datasets import load_dataset

train_data = load_dataset(
    "voidful/agent-sft-stitch-zh-tts-taste-codec-chat-sample",
    "sft",
    split="train",
)
```

## Statistics

- Dialogues: {stats['dialogues']:,}
- Assistant turns: {stats['assistant_turns']:,}
- Assistant turns per dialogue: {stats['min_assistant_turns']} to {stats['max_assistant_turns']}
- Speech segments: {stats['speech_segments']:,}
- Text-aligned frames: {stats['text_frames']:,}
- Codec tokens: {stats['codec_tokens']:,}
- Sequence length: {stats['min_length']:,} to {stats['max_length']:,}
- Codec tokens per text frame: 16

## Codec vocabulary

- Gemma 4 E2B base vocabulary: 262,144
- Added special tokens: 16 x 6,561 = 104,976
- Expanded vocabulary: 367,120
- ID formula: `262144 + codebook_index * 6561 + code`
- Token range: `<a_0>` (262144) through `<p_6560>` (367119)

The expanded model rows are newly initialized and require fine-tuning on this
dataset before codec generation is meaningful. The matching local checkpoint
uses a 131,072-token context window.
"""
    path.write_text(card, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.roundtrip_every < 0:
        raise ValueError("--roundtrip-every must be non-negative")
    records_dir = Path(args.records_dir).expanduser().resolve()
    manifest_dir = Path(args.manifest_dir).expanduser().resolve()
    codec_dir = Path(args.codec_dir).expanduser().resolve()
    tokenizer_dir = Path(args.tokenizer).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    for subdir in ("data", "sft", "shard_stats"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    selected_ids = load_selected_ids(manifest_dir)
    source_stats = json.loads((manifest_dir / "stats.json").read_text())
    record_paths = sorted(records_dir.glob("train-*.parquet"))
    if args.max_record_shards:
        record_paths = record_paths[: args.max_record_shards]
    if not record_paths:
        raise FileNotFoundError(f"No record shards found under {records_dir}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    metadata = load_codec_metadata(tokenizer_dir)
    if len(tokenizer) != metadata["expanded_vocab_size"]:
        raise RuntimeError("Expanded tokenizer vocabulary does not match metadata")
    for marker in (SPEECH_MARKER, CHAT_MARKER):
        marker_ids = tokenizer.encode(marker, add_special_tokens=False)
        if marker_ids != [tokenizer.convert_tokens_to_ids(marker)]:
            raise RuntimeError(f"Placeholder is not a single token: {marker}")

    codec_by_record = load_codec_rows(codec_dir)
    if not args.max_record_shards:
        if set(codec_by_record) != selected_ids:
            missing = selected_ids - codec_by_record.keys()
            extra = codec_by_record.keys() - selected_ids
            raise RuntimeError(
                f"Codec record mismatch: missing={len(missing)} extra={len(extra)}"
            )
        codec_count = sum(len(rows) for rows in codec_by_record.values())
        if codec_count != source_stats["selected_segments"]:
            raise RuntimeError(
                f"Codec segment count {codec_count} != "
                f"{source_stats['selected_segments']}"
            )

    shard_stats: list[dict] = []
    global_record_index = 0
    columns = ["id", "user", "msg", "available_tools", "source", "speaker"]
    for shard_index, record_path in enumerate(record_paths, start=1):
        records = [
            row
            for row in pq.read_table(record_path, columns=columns).to_pylist()
            if str(row["id"]) in selected_ids
        ]
        rich_path = output_dir / "data" / record_path.name
        sft_path = output_dir / "sft" / record_path.name
        stats_path = output_dir / "shard_stats" / record_path.with_suffix(".json").name
        if rich_path.is_file() and sft_path.is_file() and stats_path.is_file():
            if (
                pq.ParquetFile(rich_path).metadata.num_rows == len(records)
                and pq.ParquetFile(sft_path).metadata.num_rows == len(records)
            ):
                saved_stats = json.loads(stats_path.read_text())
                shard_stats.append(saved_stats)
                global_record_index += len(records)
                for record in records:
                    codec_by_record.pop(str(record["id"]), None)
                print(
                    f"Skipped built record shard {shard_index}/{len(record_paths)} "
                    f"rows={len(records)}",
                    flush=True,
                )
                continue

        rows = []
        for record in records:
            record_id = str(record["id"])
            codec_rows = codec_by_record.pop(record_id, None)
            if codec_rows is None:
                raise RuntimeError(f"Missing codec rows for {record_id}")
            global_record_index += 1
            validate = global_record_index <= 10 or (
                args.roundtrip_every > 0
                and global_record_index % args.roundtrip_every == 0
            )
            row = build_row(
                record, codec_rows, tokenizer, metadata, validate_roundtrip=validate
            )
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == len(records):
                print(
                    f"record_shard={shard_index}/{len(record_paths)} "
                    f"rows={len(rows)}/{len(records)} total={global_record_index:,}",
                    flush=True,
                )

        rich_table = pa.Table.from_pylist(rows, schema=RICH_SCHEMA)
        sft_table = pa.Table.from_pylist(
            [
                {
                    "input_ids": row["input_ids"],
                    "labels": row["labels"],
                    "length": row["length"],
                }
                for row in rows
            ],
            schema=SFT_SCHEMA,
        )
        write_parquet_atomic(rich_table, rich_path, row_group_size=16)
        write_parquet_atomic(sft_table, sft_path, row_group_size=64)
        current_stats = combine_stats([row_stats(row) for row in rows])
        stats_path.write_text(
            json.dumps(current_stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        shard_stats.append(current_stats)
        del rows, rich_table, sft_table

    stats = combine_stats(shard_stats)
    if not args.max_record_shards:
        if codec_by_record:
            raise RuntimeError(f"Unused codec records: {len(codec_by_record)}")
        if stats["dialogues"] != source_stats["complete_records"]:
            raise RuntimeError("Built dialogue count does not match manifest")
        if stats["speech_segments"] != source_stats["selected_segments"]:
            raise RuntimeError("Built speech segment count does not match manifest")

    (output_dir / "stats.json").write_text(
        json.dumps({**stats, "source": source_stats}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    shutil.copy2(tokenizer_dir / "taste_codec_vocab.json", output_dir)
    write_card(output_dir / "README.md", stats, source_stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved full dataset to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
