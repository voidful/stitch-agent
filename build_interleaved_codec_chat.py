#!/usr/bin/env python3
"""Build natural Gemma chat examples with text and Taste-S codes interleaved."""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Audio, Dataset, load_from_disk
from huggingface_hub import HfApi
from transformers import AutoTokenizer


DEFAULT_SYSTEM = (
    "你是一位台灣繁體中文語音助理。請自然、簡潔地回覆使用者。"
    "語音內容使用 <SAY>...</SAY>；其中每個文字 token 後，依序輸出 "
    "a 到 p 十六組 Taste-S FSQ code。"
)
DEFAULT_REPO_ID = "voidful/agent-sft-stitch-zh-tts-taste-codec-chat-sample"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec-dataset", default="taste_codec_sample_10")
    parser.add_argument("--tokenizer", default="gemma4_e2b_taste_codec")
    parser.add_argument("--records-glob", default="tts_hub/records/train-*.parquet")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output-dir", default="gemma4_e2b_codec_chat_sample_10")
    parser.add_argument(
        "--json-output", default="gemma4_e2b_codec_chat_sample_10.jsonl"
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


def load_codec_metadata(tokenizer_dir: Path) -> dict:
    path = tokenizer_dir / "taste_codec_vocab.json"
    if not path.is_file():
        raise FileNotFoundError(f"Codec vocabulary metadata not found: {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "base_vocab_size": 262_144,
        "num_codebooks": 16,
        "codebook_size": 6_561,
        "expanded_vocab_size": 367_120,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"Unexpected {key}: {metadata.get(key)!r}")
    return metadata


def find_user_texts(records_glob: str, record_ids: set[str]) -> dict[str, str]:
    paths = [Path(path) for path in sorted(glob.glob(records_glob))]
    if not paths:
        raise FileNotFoundError(f"No record shards matched {records_glob!r}")
    remaining = set(record_ids)
    users: dict[str, str] = {}
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=512, columns=["id", "user"]):
            for row in batch.to_pylist():
                record_id = str(row["id"])
                if record_id not in remaining:
                    continue
                user = str(row["user"]).strip()
                if not user:
                    raise RuntimeError(f"Record {record_id} has an empty user turn")
                users[record_id] = user
                remaining.remove(record_id)
            if not remaining:
                return users
    raise KeyError(
        f"Records were not found in {records_glob}: {', '.join(sorted(remaining))}"
    )


def codec_id(metadata: dict, codebook_index: int, code: int) -> int:
    return (
        metadata["base_vocab_size"]
        + codebook_index * metadata["codebook_size"]
        + code
    )


def build_interleaved_content(
    row: dict,
    tokenizer,
    metadata: dict,
    include_audio_tags: bool = True,
) -> tuple[str, list[int], list[int]]:
    text_ids = [int(token_id) for token_id in row["text_token_ids"]]
    codec_indices = row["codec_indices"]
    if len(codec_indices) != len(text_ids):
        raise RuntimeError(
            f"Text/codec frame mismatch: {len(text_ids)} vs {len(codec_indices)}"
        )

    expected_text_ids = tokenizer.encode(
        " " + row["text"].strip(), add_special_tokens=False
    )
    if text_ids != expected_text_ids:
        raise RuntimeError(
            "Expanded E2B tokenizer does not preserve the Taste-S text-token alignment"
        )

    interleaved_ids: list[int] = []
    if include_audio_tags:
        start_id = tokenizer.convert_tokens_to_ids(metadata["audio_start_token"])
        end_id = tokenizer.convert_tokens_to_ids(metadata["audio_end_token"])
        if start_id == tokenizer.unk_token_id or end_id == tokenizer.unk_token_id:
            raise RuntimeError("Gemma audio boundary tokens are missing")
        interleaved_ids.append(start_id)
    flat_codec_ids: list[int] = []
    for text_id, frame in zip(text_ids, codec_indices, strict=True):
        if len(frame) != metadata["num_codebooks"]:
            raise RuntimeError(f"Expected 16 codes per frame, got {len(frame)}")
        interleaved_ids.append(text_id)
        for codebook_index, value in enumerate(frame):
            code = int(value)
            if not 0 <= code < metadata["codebook_size"]:
                raise RuntimeError(f"Codec value out of range: {code}")
            token_id = codec_id(metadata, codebook_index, code)
            if tokenizer.convert_ids_to_tokens(token_id) != (
                f"<{metadata['codebook_names'][codebook_index]}_{code}>"
            ):
                raise RuntimeError(f"Codec mapping mismatch for token ID {token_id}")
            interleaved_ids.append(token_id)
            flat_codec_ids.append(token_id)
    if include_audio_tags:
        interleaved_ids.append(end_id)

    content = tokenizer.decode(
        interleaved_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    round_trip_ids = tokenizer.encode(content, add_special_tokens=False)
    if round_trip_ids != interleaved_ids:
        for index, (expected, actual) in enumerate(
            zip(interleaved_ids, round_trip_ids, strict=False)
        ):
            if expected != actual:
                raise RuntimeError(
                    f"Interleaved content failed round trip at token {index}: "
                    f"{expected} != {actual}"
                )
        raise RuntimeError(
            f"Interleaved round-trip length mismatch: {len(interleaved_ids)} vs "
            f"{len(round_trip_ids)}"
        )
    return content, interleaved_ids, flat_codec_ids


def input_ids_from_template_result(result) -> list[int]:
    if isinstance(result, Mapping):
        return list(result["input_ids"])
    return list(result)


def build_chat_row(
    source: dict,
    codec_dataset_index: int,
    user_text: str,
    tokenizer,
    tokenizer_dir: Path,
    metadata: dict,
) -> dict:
    assistant_content, assistant_ids, flat_codec_ids = build_interleaved_content(
        source, tokenizer, metadata, include_audio_tags=False
    )
    prompt_messages = [
        {"role": "system", "content": DEFAULT_SYSTEM},
        {"role": "user", "content": user_text},
    ]
    messages = prompt_messages + [
        {"role": "assistant", "content": f"<SAY>{assistant_content}</SAY>"}
    ]
    assistant_ids = tokenizer.encode(
        messages[-1]["content"], add_special_tokens=False
    )
    prompt_ids = input_ids_from_template_result(
        tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    input_ids = input_ids_from_template_result(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    if input_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError("Rendered full chat does not begin with the generation prompt")
    assistant_start = len(prompt_ids)
    assistant_end = assistant_start + len(assistant_ids)
    if input_ids[assistant_start:assistant_end] != assistant_ids:
        raise RuntimeError("Interleaved assistant IDs changed inside the chat template")

    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]
    rendered_chat = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {
        "conversation_id": f"{source['record_id']}__seg_{int(source['seg_index'])}",
        "codec_dataset_index": codec_dataset_index,
        "record_id": source["record_id"],
        "seg_index": int(source["seg_index"]),
        "source": source["source"],
        "speaker": source["speaker"],
        "user_text": user_text,
        "assistant_text": source["text"],
        "messages": messages,
        "rendered_chat": rendered_chat,
        "input_ids": input_ids,
        "labels": labels,
        "length": len(input_ids),
        "prompt_length": len(prompt_ids),
        "assistant_content_token_ids": assistant_ids,
        "text_token_ids": [int(value) for value in source["text_token_ids"]],
        "codec_indices": [
            [int(value) for value in frame] for frame in source["codec_indices"]
        ],
        "codec_token_ids": flat_codec_ids,
        "text_token_count": len(source["text_token_ids"]),
        "codec_token_count": len(flat_codec_ids),
        "codec_tokens_per_text_token": metadata["num_codebooks"],
        "codec_model": source["codec_model"],
        "tokenizer_base": "google/gemma-4-E2B",
        "expanded_vocab_size": metadata["expanded_vocab_size"],
        "codec_token_id_offset": metadata["base_vocab_size"],
        "tokenizer_artifact": tokenizer_dir.name,
        "format": metadata["format"],
    }


def write_dataset_card(path: Path, rows: list[dict], repo_id: str) -> None:
    total_frames = sum(row["text_token_count"] for row in rows)
    total_codec_tokens = sum(row["codec_token_count"] for row in rows)
    card = f"""---
language:
- zh
task_categories:
- text-generation
pretty_name: Gemma 4 E2B Taste-S Interleaved Codec Chat Sample
size_categories:
- n<1K
---

# Gemma 4 E2B Taste-S interleaved chat sample

This dataset contains {len(rows)} Traditional Chinese chat examples built from
`voidful/agent-sft-stitch-zh-tts` synthesized speech and Taste-S grouped-FSQ
codes. Each assistant speech segment is formatted as:

```text
<|audio> text_token <a_code> <b_code> ... <p_code> ... <audio|>
```

## Codec vocabulary

- Gemma 4 E2B base vocabulary: 262,144 tokens
- Codec groups: 16 (`a` through `p`)
- Codes per group: 6,561
- Added special tokens: 104,976
- Expanded vocabulary: 367,120
- ID formula: `262144 + codebook_index * 6561 + code`
- First token: `<a_0>` = 262144
- Last token: `<p_6560>` = 367119

The sample has {total_frames} text-aligned frames and {total_codec_tokens}
codec tokens. `input_ids` and `labels` are ready for causal SFT; system and user
prompt labels are masked with `-100`.

Vocabulary expansion only initializes new model rows. The model must be trained
on interleaved examples before it learns the codec semantics.

Repository: `{repo_id}`
"""
    path.write_text(card, encoding="utf-8")


def prepare_output(path: Path, overwrite: bool) -> None:
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def main() -> None:
    args = parse_args()
    tokenizer_dir = Path(args.tokenizer).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    json_output = Path(args.json_output).expanduser().resolve()
    prepare_output(output_dir, args.overwrite)
    prepare_output(json_output, args.overwrite)

    metadata = load_codec_metadata(tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    if len(tokenizer) != metadata["expanded_vocab_size"]:
        raise RuntimeError(
            f"Tokenizer has {len(tokenizer):,} tokens; expected "
            f"{metadata['expanded_vocab_size']:,}"
        )
    if not tokenizer.chat_template:
        raise RuntimeError("Expanded tokenizer does not have a chat template")

    codec_dataset = load_from_disk(args.codec_dataset)
    if "audio" in codec_dataset.column_names:
        codec_dataset = codec_dataset.cast_column("audio", Audio(decode=False))
    if args.limit <= 0:
        raise ValueError("--limit must be positive")
    start = args.start_index
    stop = min(start + args.limit, len(codec_dataset))
    if not 0 <= start < len(codec_dataset) or stop - start != args.limit:
        raise IndexError(
            f"Requested rows {start}:{start + args.limit}, but dataset has "
            f"{len(codec_dataset)} rows"
        )
    sources = [codec_dataset[index] for index in range(start, stop)]
    user_texts = find_user_texts(
        args.records_glob, {str(source["record_id"]) for source in sources}
    )
    rows = []
    for codec_dataset_index, source in zip(range(start, stop), sources, strict=True):
        row = build_chat_row(
            source,
            codec_dataset_index,
            user_texts[str(source["record_id"])],
            tokenizer,
            tokenizer_dir,
            metadata,
        )
        rows.append(row)
        print(
            f"Built {len(rows)}/{args.limit}: {row['conversation_id']} "
            f"({row['text_token_count']} frames)",
            flush=True,
        )

    dataset = Dataset.from_list(rows)
    dataset.save_to_disk(output_dir)
    with json_output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    card_path = output_dir / "README.md"
    write_dataset_card(card_path, rows, args.repo_id)

    supervised = sum(
        label != -100 for row in rows for label in row["labels"]
    )
    print(dataset, flush=True)
    print(f"Saved Hugging Face dataset to {output_dir}", flush=True)
    print(f"Saved readable JSONL to {json_output}", flush=True)
    print(
        f"Chat tokens={sum(row['length'] for row in rows):,}, "
        f"supervised={supervised:,}",
        flush=True,
    )
    print(
        f"Assistant frames={sum(row['text_token_count'] for row in rows):,}, "
        f"codec tokens={sum(row['codec_token_count'] for row in rows):,} "
        f"(16 per frame)",
        flush=True,
    )

    if args.push:
        commit = dataset.push_to_hub(
            args.repo_id,
            split="train",
            token=True,
            private=args.private,
            commit_message=f"Add {len(dataset)} interleaved Taste-S chat samples",
        )
        api = HfApi(token=True)
        api.upload_file(
            path_or_fileobj=card_path,
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message="Add dataset card",
        )
        api.upload_file(
            path_or_fileobj=tokenizer_dir / "taste_codec_vocab.json",
            path_in_repo="taste_codec_vocab.json",
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message="Add codec vocabulary mapping",
        )
        print(f"Uploaded dataset: {commit.repo_url}", flush=True)


if __name__ == "__main__":
    main()
