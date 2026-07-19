#!/usr/bin/env python3
"""Expand a Gemma 4 checkpoint with the complete 16x6561 Taste-S codec vocabulary."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration


BASE_VOCAB_SIZE = 262_144
NUM_CODEBOOKS = 16
CODEBOOK_SIZE = 6_561
NUM_CODEC_TOKENS = NUM_CODEBOOKS * CODEBOOK_SIZE
CODEBOOK_NAMES = tuple(chr(ord("a") + index) for index in range(NUM_CODEBOOKS))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="gemma4_e2b_base")
    parser.add_argument("--output-dir", default="gemma4_e2b_taste_codec")
    parser.add_argument(
        "--chat-template",
        default="gemma4_e4b_stitch_zh_bf16/chat_template.jinja",
        help="Gemma 4 chat template to attach to the base E2B tokenizer.",
    )
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument(
        "--tokenizer-only",
        action="store_true",
        help="Build and verify only the expanded tokenizer.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def codec_token(codebook_index: int, code: int) -> str:
    return f"<{CODEBOOK_NAMES[codebook_index]}_{code}>"


def build_codec_tokens() -> list[str]:
    return [
        codec_token(codebook_index, code)
        for codebook_index in range(NUM_CODEBOOKS)
        for code in range(CODEBOOK_SIZE)
    ]


def prepare_staging_dir(output_dir: Path, overwrite: bool) -> Path:
    staging_dir = output_dir.with_name(f".{output_dir.name}.tmp")
    for path in (output_dir, staging_dir):
        if not path.exists():
            continue
        if not overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    staging_dir.mkdir(parents=True)
    return staging_dir


def build_tokenizer(base_model: Path, chat_template_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if len(tokenizer) != BASE_VOCAB_SIZE:
        raise RuntimeError(
            f"Expected base vocabulary {BASE_VOCAB_SIZE:,}, got {len(tokenizer):,}"
        )

    codec_tokens = build_codec_tokens()
    added = tokenizer.add_special_tokens(
        {"additional_special_tokens": codec_tokens}
    )
    if added != NUM_CODEC_TOKENS:
        raise RuntimeError(f"Expected to add {NUM_CODEC_TOKENS:,} tokens, added {added:,}")

    expected_size = BASE_VOCAB_SIZE + NUM_CODEC_TOKENS
    if len(tokenizer) != expected_size:
        raise RuntimeError(f"Expected vocabulary {expected_size:,}, got {len(tokenizer):,}")

    for codebook_index in range(NUM_CODEBOOKS):
        first = codec_token(codebook_index, 0)
        last = codec_token(codebook_index, CODEBOOK_SIZE - 1)
        expected_first_id = BASE_VOCAB_SIZE + codebook_index * CODEBOOK_SIZE
        expected_last_id = expected_first_id + CODEBOOK_SIZE - 1
        if tokenizer.convert_tokens_to_ids(first) != expected_first_id:
            raise RuntimeError(f"Unexpected token id for {first}")
        if tokenizer.convert_tokens_to_ids(last) != expected_last_id:
            raise RuntimeError(f"Unexpected token id for {last}")

    special_ids = set(tokenizer.all_special_ids)
    if any(
        tokenizer.convert_tokens_to_ids(token) not in special_ids
        for token in (
            codec_token(0, 0),
            codec_token(0, CODEBOOK_SIZE - 1),
            codec_token(NUM_CODEBOOKS - 1, 0),
            codec_token(NUM_CODEBOOKS - 1, CODEBOOK_SIZE - 1),
        )
    ):
        raise RuntimeError("Codec tokens were not registered as special tokens")

    if not chat_template_path.is_file():
        raise FileNotFoundError(f"Chat template not found: {chat_template_path}")
    tokenizer.chat_template = chat_template_path.read_text(encoding="utf-8")
    return tokenizer


def build_metadata(base_model: Path, tokenizer) -> dict:
    return {
        "format": "taste_s_fsq_interleaved_v1",
        "base_model": str(base_model),
        "base_vocab_size": BASE_VOCAB_SIZE,
        "num_codebooks": NUM_CODEBOOKS,
        "codebook_size": CODEBOOK_SIZE,
        "num_codec_tokens": NUM_CODEC_TOKENS,
        "codebook_names": list(CODEBOOK_NAMES),
        "token_pattern": "<{codebook_name}_{code}>",
        "id_formula": (
            "base_vocab_size + codebook_index * codebook_size + code"
        ),
        "first_codec_token": codec_token(0, 0),
        "first_codec_token_id": BASE_VOCAB_SIZE,
        "last_codec_token": codec_token(NUM_CODEBOOKS - 1, CODEBOOK_SIZE - 1),
        "last_codec_token_id": len(tokenizer) - 1,
        "expanded_vocab_size": len(tokenizer),
        "frame_layout": "text_token, a_code, b_code, ..., p_code",
        "speech_wrapper": "<SAY>...</SAY>",
        "uses_native_audio_boundary_tokens": False,
        "audio_start_token": "<|audio>",
        "audio_end_token": "<audio|>",
        "new_embedding_initialization": "transformers default initializer (mean_resizing=False)",
    }


def write_model_card(path: Path, metadata: dict, tokenizer_only: bool) -> None:
    artifact = "tokenizer" if tokenizer_only else "checkpoint"
    card = f"""---
library_name: transformers
base_model: {metadata['base_model']}
---

# Gemma 4 with Taste-S codec vocabulary

This local {artifact} extends the 262,144-token Gemma 4 vocabulary with all
16 x 6,561 = 104,976 grouped-FSQ codes from Taste-S.

- Codec token range: `{metadata['first_codec_token']}` (ID {metadata['first_codec_token_id']})
  through `{metadata['last_codec_token']}` (ID {metadata['last_codec_token_id']})
- Expanded vocabulary: {metadata['expanded_vocab_size']:,}
- Per-frame order: text token, then codebooks `a` through `p`

The added model rows are newly initialized. Vocabulary expansion alone does not
teach the model codec semantics; train or fine-tune it on interleaved examples.
"""
    path.write_text(card, encoding="utf-8")


def verify_saved_tokenizer(output_dir: Path, metadata: dict) -> None:
    tokenizer = AutoTokenizer.from_pretrained(output_dir, use_fast=True)
    if len(tokenizer) != metadata["expanded_vocab_size"]:
        raise RuntimeError("Reloaded tokenizer vocabulary size does not match")
    probes = (
        (codec_token(0, 0), BASE_VOCAB_SIZE),
        (codec_token(0, CODEBOOK_SIZE - 1), BASE_VOCAB_SIZE + CODEBOOK_SIZE - 1),
        (codec_token(1, 0), BASE_VOCAB_SIZE + CODEBOOK_SIZE),
        (codec_token(NUM_CODEBOOKS - 1, CODEBOOK_SIZE - 1), len(tokenizer) - 1),
    )
    special_ids = set(tokenizer.all_special_ids)
    for token, expected_id in probes:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id != expected_id or tokenizer.encode(
            token, add_special_tokens=False
        ) != [expected_id]:
            raise RuntimeError(f"Reloaded tokenizer failed atomic encoding for {token}")
        if token_id not in special_ids:
            raise RuntimeError(f"Reloaded tokenizer lost special status for {token}")
    if not tokenizer.chat_template:
        raise RuntimeError("Reloaded tokenizer lost its chat template")


def resize_and_save_model(
    base_model: Path,
    staging_dir: Path,
    expanded_vocab_size: int,
    max_shard_size: str,
) -> None:
    print(f"Loading Gemma 4 from {base_model}", flush=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    was_tied = (
        model.get_input_embeddings().weight.data_ptr()
        == model.get_output_embeddings().weight.data_ptr()
    )
    old_input_shape = tuple(model.get_input_embeddings().weight.shape)
    old_ple_shape = tuple(model.get_per_layer_input_embeddings().weight.shape)
    print(
        f"Resizing vocabulary {old_input_shape[0]:,} -> {expanded_vocab_size:,}",
        flush=True,
    )
    model.resize_token_embeddings(expanded_vocab_size, mean_resizing=False)

    input_shape = tuple(model.get_input_embeddings().weight.shape)
    output_shape = tuple(model.get_output_embeddings().weight.shape)
    ple_shape = tuple(model.get_per_layer_input_embeddings().weight.shape)
    if input_shape[0] != expanded_vocab_size:
        raise RuntimeError(f"Input embedding was not resized: {input_shape}")
    if output_shape[0] != expanded_vocab_size:
        raise RuntimeError(f"LM head was not resized: {output_shape}")
    if ple_shape[0] != expanded_vocab_size:
        raise RuntimeError(f"Per-layer embedding was not resized: {ple_shape}")
    if model.config.text_config.vocab_size != expanded_vocab_size:
        raise RuntimeError("text_config.vocab_size was not updated")
    if model.config.text_config.vocab_size_per_layer_input != expanded_vocab_size:
        raise RuntimeError("text_config.vocab_size_per_layer_input was not updated")
    is_tied = (
        model.get_input_embeddings().weight.data_ptr()
        == model.get_output_embeddings().weight.data_ptr()
    )
    if is_tied != was_tied:
        raise RuntimeError("Vocabulary resize changed input/output embedding tying")

    print(f"Input embedding: {old_input_shape} -> {input_shape}", flush=True)
    print(f"Per-layer embedding: {old_ple_shape} -> {ple_shape}", flush=True)
    print(
        f"LM head: {output_shape} ({'tied' if is_tied else 'independent'})",
        flush=True,
    )
    model.save_pretrained(
        staging_dir,
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )


def main() -> None:
    args = parse_args()
    base_model = Path(args.base_model).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    chat_template_path = Path(args.chat_template).expanduser().resolve()
    if not (base_model / "config.json").is_file():
        raise FileNotFoundError(f"Base model config not found under {base_model}")

    staging_dir = prepare_staging_dir(output_dir, args.overwrite)
    try:
        tokenizer = build_tokenizer(base_model, chat_template_path)
        metadata = build_metadata(base_model, tokenizer)

        if not args.tokenizer_only:
            resize_and_save_model(
                base_model,
                staging_dir,
                len(tokenizer),
                args.max_shard_size,
            )
        tokenizer.save_pretrained(staging_dir)

        processor_config = base_model / "processor_config.json"
        if processor_config.is_file():
            shutil.copy2(processor_config, staging_dir / processor_config.name)
        generation_config = base_model / "generation_config.json"
        if args.tokenizer_only and generation_config.is_file():
            shutil.copy2(generation_config, staging_dir / generation_config.name)

        (staging_dir / "taste_codec_vocab.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        write_model_card(staging_dir / "README.md", metadata, args.tokenizer_only)
        verify_saved_tokenizer(staging_dir, metadata)
        staging_dir.rename(output_dir)
    except Exception:
        print(f"Expansion failed; partial output remains at {staging_dir}", flush=True)
        raise

    print(
        f"Saved {'tokenizer' if args.tokenizer_only else 'model'} to {output_dir}",
        flush=True,
    )
    print(
        f"Codec IDs: {metadata['first_codec_token_id']:,}.."
        f"{metadata['last_codec_token_id']:,}; vocabulary={len(tokenizer):,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
