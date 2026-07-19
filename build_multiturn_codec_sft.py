#!/usr/bin/env python3
"""Build multi-turn Gemma E2B SFT data with every speech segment codec-interleaved."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Audio, Dataset, Features, Sequence, Value, load_from_disk
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from build_interleaved_codec_chat import (
    build_interleaved_content,
    load_codec_metadata,
)


DEFAULT_REPO_ID = "voidful/agent-sft-stitch-zh-tts-taste-codec-chat-sample"
SAY_RE = re.compile(r"<SAY>(.*?)</SAY>", re.DOTALL)
TOOL_RESULT_RE = re.compile(r"<TOOL_RESULT>.*?</TOOL_RESULT>", re.DOTALL)
MODEL_TURN_RE = re.compile(r"<\|turn>model\n(.*?)<turn\|>\n", re.DOTALL)
SAY_CODEC_RE = re.compile(r"<SAY>.*?</SAY>", re.DOTALL)

SYSTEM_PROMPT = (
    "你是一位台灣繁體中文語音助理，使用 STITCH-S 多輪工具工作流。"
    "第一個助理回覆必須立刻以 <SAY> 開頭。只有 <SAY>...</SAY> 內是合成語音，"
    "每個文字 token 後依序輸出 a 到 p 十六組 Taste-S FSQ code。"
    "不使用 Gemma 原生 audio tags。[SOPR]...[EOPR] 是模型的內部 reasoning，"
    "工具呼叫使用 <TOOL_CALL> 標記。"
    "以 <TOOL_RESULT> 標記的 user turn 是環境提供的工具結果，不可由助理自行生成。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-glob", default="tts_hub/records/train-*.parquet")
    parser.add_argument("--record-ids", default="multiturn_record_ids_10.json")
    parser.add_argument("--codec-dataset", default="taste_codec_multiturn_10")
    parser.add_argument("--tokenizer", default="gemma4_e2b_taste_codec")
    parser.add_argument("--output-rich", default="gemma4_e2b_codec_multiturn_chat_10")
    parser.add_argument("--output-sft", default="gemma4_e2b_codec_multiturn_sft_10")
    parser.add_argument(
        "--json-output", default="gemma4_e2b_codec_multiturn_chat_10.jsonl"
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--push", action="store_true")
    parser.add_argument(
        "--private",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def load_record_ids(path: Path) -> list[str]:
    record_ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record_ids, list) or len(record_ids) != 10:
        raise ValueError(f"Expected exactly 10 record IDs in {path}")
    record_ids = [str(record_id) for record_id in record_ids]
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("Record IDs must be unique")
    return record_ids


def load_records(pattern: str, record_ids: list[str]) -> dict[str, dict]:
    paths = sorted(Path().glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No record shards matched {pattern!r}")
    wanted = set(record_ids)
    records: dict[str, dict] = {}
    columns = [
        "id",
        "user",
        "msg",
        "available_tools",
        "source",
        "speaker",
    ]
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


def load_codec_rows(path: str) -> dict[tuple[str, int], dict]:
    dataset = load_from_disk(path)
    if "audio" in dataset.column_names:
        dataset = dataset.cast_column("audio", Audio(decode=False))
    rows: dict[tuple[str, int], dict] = {}
    for row in dataset:
        key = (str(row["record_id"]), int(row["seg_index"]))
        if key in rows:
            raise RuntimeError(f"Duplicate codec row: {key}")
        rows[key] = row
    return rows


def replace_speech_segments(
    record: dict,
    codec_rows: dict[tuple[str, int], dict],
    tokenizer,
    codec_metadata: dict,
) -> tuple[str, list[dict], int]:
    record_id = str(record["id"])
    segment_indices = sorted(
        seg_index for rid, seg_index in codec_rows if rid == record_id
    )
    say_matches = list(SAY_RE.finditer(record["msg"]))
    if len(segment_indices) != len(say_matches):
        raise RuntimeError(
            f"{record_id}: {len(say_matches)} SAY tags != "
            f"{len(segment_indices)} codec segments"
        )

    speech_segments: list[dict] = []
    total_codec_tokens = 0
    replacements: list[str] = []
    cursor = 0
    for match, seg_index in zip(say_matches, segment_indices, strict=True):
        row = codec_rows[(record_id, seg_index)]
        say_text = match.group(1).strip()
        if normalize_text(say_text) != normalize_text(row["text"]):
            raise RuntimeError(f"{record_id} segment {seg_index}: SAY text mismatch")
        content, content_ids, codec_ids = build_interleaved_content(
            row,
            tokenizer,
            codec_metadata,
            include_audio_tags=False,
        )
        replacements.append(record["msg"][cursor : match.start()])
        replacements.append(f"<SAY>{content}</SAY>")
        cursor = match.end()
        total_codec_tokens += len(codec_ids)
        speech_segments.append(
            {
                "seg_index": seg_index,
                "text": row["text"],
                "text_token_count": len(row["text_token_ids"]),
                "codec_token_count": len(codec_ids),
                "assistant_content_token_count": len(content_ids),
            }
        )
    replacements.append(record["msg"][cursor:])
    return "".join(replacements), speech_segments, total_codec_tokens


def build_messages(record: dict, converted_msg: str) -> list[dict[str, str]]:
    tools = record["available_tools"]
    if isinstance(tools, str):
        tools_text = tools
    else:
        tools_text = json.dumps(tools, ensure_ascii=False)
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT + "\n\n可用工具：\n" + tools_text,
        },
        {"role": "user", "content": str(record["user"]).strip()},
    ]

    cursor = 0
    for match in TOOL_RESULT_RE.finditer(converted_msg):
        assistant_content = converted_msg[cursor : match.start()].strip()
        if not assistant_content:
            raise RuntimeError(f"{record['id']}: empty assistant turn before tool result")
        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": match.group(0).strip()})
        cursor = match.end()
    final_content = converted_msg[cursor:].strip()
    if not final_content:
        raise RuntimeError(f"{record['id']}: empty final assistant turn")
    messages.append({"role": "assistant", "content": final_content})

    roles = [message["role"] for message in messages[1:]]
    if any(left == right for left, right in zip(roles, roles[1:])):
        raise RuntimeError(f"{record['id']}: messages do not alternate roles")
    if roles[-1] != "assistant" or roles.count("assistant") < 2:
        raise RuntimeError(f"{record['id']}: dialogue is not multi-turn")
    return messages


def tokenize_and_mask(messages: list[dict], tokenizer) -> tuple[str, list[int], list[int]]:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    encoding = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids = list(encoding["input_ids"])
    offsets = list(encoding["offset_mapping"])
    assistant_spans = [
        (match.start(1), match.end()) for match in MODEL_TURN_RE.finditer(rendered)
    ]
    expected_turns = sum(message["role"] == "assistant" for message in messages)
    if len(assistant_spans) != expected_turns:
        raise RuntimeError(
            f"Rendered {len(assistant_spans)} model turns; expected {expected_turns}"
        )

    labels = []
    for token_id, (start, end) in zip(input_ids, offsets, strict=True):
        supervised = start != end and any(
            start < span_end and end > span_start
            for span_start, span_end in assistant_spans
        )
        labels.append(token_id if supervised else -100)
    return rendered, input_ids, labels


def build_row(
    record: dict,
    codec_rows: dict[tuple[str, int], dict],
    tokenizer,
    codec_metadata: dict,
) -> dict:
    converted, speech_segments, expected_codec_tokens = replace_speech_segments(
        record, codec_rows, tokenizer, codec_metadata
    )
    messages = build_messages(record, converted)
    first_assistant = next(
        message for message in messages if message["role"] == "assistant"
    )
    if not first_assistant["content"].startswith("<SAY>"):
        raise RuntimeError(f"{record['id']}: first model output does not start with <SAY>")
    assistant_contents = [
        message["content"] for message in messages if message["role"] == "assistant"
    ]
    say_codec_count = sum(
        len(SAY_CODEC_RE.findall(content)) for content in assistant_contents
    )
    native_audio_tag_count = sum(
        content.count("<|audio>") + content.count("<audio|>")
        for content in assistant_contents
    )
    if say_codec_count != len(speech_segments) or native_audio_tag_count:
        raise RuntimeError(
            f"{record['id']}: {say_codec_count} SAY codec blocks for "
            f"{len(speech_segments)} speech segments; native audio tags="
            f"{native_audio_tag_count}"
        )
    rendered, input_ids, labels = tokenize_and_mask(messages, tokenizer)
    if "<|audio>" in rendered or "<audio|>" in rendered:
        raise RuntimeError(f"{record['id']}: rendered chat contains native audio tags")
    codec_offset = codec_metadata["base_vocab_size"]
    codec_tokens_in_input = sum(token_id >= codec_offset for token_id in input_ids)
    supervised_codec_tokens = sum(
        label >= codec_offset for label in labels if label != -100
    )
    if codec_tokens_in_input != expected_codec_tokens:
        raise RuntimeError(
            f"{record['id']}: input has {codec_tokens_in_input} codec tokens; "
            f"expected {expected_codec_tokens}"
        )
    if supervised_codec_tokens != expected_codec_tokens:
        raise RuntimeError(
            f"{record['id']}: only {supervised_codec_tokens}/{expected_codec_tokens} "
            "codec tokens are supervised"
        )
    if any(
        label != -100 and label != token_id
        for token_id, label in zip(input_ids, labels, strict=True)
    ):
        raise RuntimeError(f"{record['id']}: invalid causal labels")
    if not all(0 <= token_id < codec_metadata["expanded_vocab_size"] for token_id in input_ids):
        raise RuntimeError(f"{record['id']}: token ID outside expanded vocabulary")

    assistant_turns = sum(message["role"] == "assistant" for message in messages)
    tool_result_turns = sum(
        message["role"] == "user"
        and message["content"].startswith("<TOOL_RESULT>")
        for message in messages
    )
    return {
        "conversation_id": str(record["id"]),
        "source": record["source"],
        "speaker": record["speaker"],
        "messages": messages,
        "rendered_chat": rendered,
        "input_ids": input_ids,
        "labels": labels,
        "length": len(input_ids),
        "message_count": len(messages),
        "assistant_turn_count": assistant_turns,
        "tool_result_turn_count": tool_result_turns,
        "speech_segment_count": len(speech_segments),
        "text_frame_count": sum(
            segment["text_token_count"] for segment in speech_segments
        ),
        "codec_token_count": expected_codec_tokens,
        "supervised_token_count": sum(label != -100 for label in labels),
        "speech_segments": speech_segments,
        "tokenizer_base": "google/gemma-4-E2B",
        "expanded_vocab_size": codec_metadata["expanded_vocab_size"],
        "format": "taste_s_fsq_interleaved_multiturn_v3",
    }


def prepare_output(path: Path, overwrite: bool) -> None:
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def build_sft_dataset(rows: list[dict]) -> Dataset:
    features = Features(
        {
            "input_ids": Sequence(Value("int32")),
            "labels": Sequence(Value("int32")),
            "length": Value("int32"),
        }
    )
    return Dataset.from_list(
        [
            {
                "input_ids": row["input_ids"],
                "labels": row["labels"],
                "length": row["length"],
            }
            for row in rows
        ],
        features=features,
    )


def write_dataset_card(path: Path, rows: list[dict]) -> None:
    total_speech = sum(row["speech_segment_count"] for row in rows)
    total_frames = sum(row["text_frame_count"] for row in rows)
    total_codec = sum(row["codec_token_count"] for row in rows)
    min_turns = min(row["assistant_turn_count"] for row in rows)
    max_turns = max(row["assistant_turn_count"] for row in rows)
    card = f"""---
language:
- zh
task_categories:
- text-generation
pretty_name: Gemma 4 E2B Taste-S Multi-turn Codec SFT Sample
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
- config_name: sft
  data_files:
  - split: train
    path: sft/train-*
---

# Gemma 4 E2B Taste-S multi-turn codec SFT sample

This repository contains 10 complete Traditional Chinese agent dialogues. Each
dialogue alternates assistant turns with environment-provided
`<TOOL_RESULT>` user turns. The first model output starts immediately with
`<SAY>`, and every one of the {total_speech} assistant speech segments uses:

```text
<SAY> text_token <a_code> ... <p_code> ... </SAY>
```

`[SOPR]...[EOPR]` remains textual model reasoning, `<TOOL_CALL>` is supervised
model output, and `<TOOL_RESULT>` is masked environment input. Gemma native
`<|audio>` and `<audio|>` tags are not used.

## Configurations

- `default`: complete `messages`, rendered chat, training tensors, and metadata.
- `sft`: only `input_ids`, `labels`, and `length`; directly compatible with the
  local `train_sft.py` `PadCollator`.

```python
from datasets import load_dataset

train_data = load_dataset(
    "voidful/agent-sft-stitch-zh-tts-taste-codec-chat-sample",
    "sft",
    split="train",
)
```

System, original user, and `<TOOL_RESULT>` turns are masked with `-100`.
Assistant speech, reasoning, tool calls, and turn endings are supervised.

## Statistics

- Dialogues: {len(rows)}
- Assistant turns per dialogue: {min_turns} to {max_turns}
- Speech segments: {total_speech}
- Text-aligned frames: {total_frames}
- Codec tokens: {total_codec}
- Codec tokens per text frame: 16

## Codec vocabulary

- Gemma 4 E2B base vocabulary: 262,144
- Added special tokens: 16 x 6,561 = 104,976
- Expanded vocabulary: 367,120
- ID formula: `262144 + codebook_index * 6561 + code`
- Token range: `<a_0>` (262144) through `<p_6560>` (367119)

The matching expanded model rows are newly initialized and require fine-tuning
on this SFT data before the model learns codec semantics.
"""
    path.write_text(card, encoding="utf-8")


def push_datasets(
    rich_dataset: Dataset,
    sft_dataset: Dataset,
    repo_id: str,
    private: bool,
    card_path: Path,
    mapping_path: Path,
) -> None:
    rich_dataset.push_to_hub(
        repo_id,
        config_name="default",
        set_default=True,
        split="train",
        token=True,
        private=private,
        commit_message="Replace sample with 10 complete multi-turn codec dialogues",
    )
    commit = sft_dataset.push_to_hub(
        repo_id,
        config_name="sft",
        split="train",
        token=True,
        private=private,
        commit_message="Add train-ready Gemma E2B SFT configuration",
    )
    api = HfApi(token=True)
    api.upload_file(
        path_or_fileobj=card_path,
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Document multi-turn and SFT configurations",
    )
    api.upload_file(
        path_or_fileobj=mapping_path,
        path_in_repo="taste_codec_vocab.json",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Update codec vocabulary mapping",
    )
    print(f"Uploaded dataset: {commit.repo_url}", flush=True)


def main() -> None:
    args = parse_args()
    tokenizer_dir = Path(args.tokenizer).expanduser().resolve()
    output_rich = Path(args.output_rich).expanduser().resolve()
    output_sft = Path(args.output_sft).expanduser().resolve()
    json_output = Path(args.json_output).expanduser().resolve()
    for path in (output_rich, output_sft, json_output):
        prepare_output(path, args.overwrite)

    record_ids = load_record_ids(Path(args.record_ids))
    records = load_records(args.records_glob, record_ids)
    codec_rows = load_codec_rows(args.codec_dataset)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    codec_metadata = load_codec_metadata(tokenizer_dir)
    if len(tokenizer) != codec_metadata["expanded_vocab_size"]:
        raise RuntimeError("Tokenizer vocabulary does not match codec metadata")

    rows = []
    for record_id in record_ids:
        row = build_row(
            records[record_id], codec_rows, tokenizer, codec_metadata
        )
        rows.append(row)
        print(
            f"Built {len(rows)}/10: {record_id} | "
            f"assistant_turns={row['assistant_turn_count']} | "
            f"speech={row['speech_segment_count']} | length={row['length']}",
            flush=True,
        )

    used_record_ids = {row["conversation_id"] for row in rows}
    unused_codec_rows = [
        key for key in codec_rows if key[0] not in used_record_ids
    ]
    if unused_codec_rows:
        raise RuntimeError(f"Codec dataset has unused rows: {unused_codec_rows[:3]}")

    rich_dataset = Dataset.from_list(rows)
    sft_dataset = build_sft_dataset(rows)
    rich_dataset.save_to_disk(output_rich)
    sft_dataset.save_to_disk(output_sft)
    with json_output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    card_path = output_rich / "README.md"
    write_dataset_card(card_path, rows)

    print(rich_dataset, flush=True)
    print(sft_dataset, flush=True)
    print(
        f"Saved {len(rows)} multi-turn dialogues; "
        f"codec_tokens={sum(row['codec_token_count'] for row in rows):,}",
        flush=True,
    )
    if args.push:
        push_datasets(
            rich_dataset,
            sft_dataset,
            args.repo_id,
            args.private,
            card_path,
            tokenizer_dir / "taste_codec_vocab.json",
        )


if __name__ == "__main__":
    main()
