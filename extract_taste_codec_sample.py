#!/usr/bin/env python3
"""Extract Taste-S FSQ indices for a small local TTS sample and optionally upload it."""

from __future__ import annotations

import argparse
import contextlib
import gc
import glob
import io
import json
import math
import os
import shutil
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Unable to import Axes3D.*")
warnings.filterwarnings("ignore", message="Pandas requires version.*")

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from datasets import Audio, Dataset, Features, Sequence, Value
from packaging.version import Version
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
import transformers


DEFAULT_MODEL_ID = "andybi7676/taste-s-en-zhtw-small-gemma4"
DEFAULT_TOKENIZER_ID = "google/gemma-4-E4B"
DEFAULT_REPO_ID = "voidful/agent-sft-stitch-zh-tts-taste-codec-sample"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", default="tts_hub/data/train-*.parquet")
    parser.add_argument("--model-dir", default="taste-s-en-zhtw-small-gemma4")
    parser.add_argument(
        "--text-tokenizer",
        default="gemma4_e4b_stitch_zh_bf16",
        help="Local Gemma 4 tokenizer directory or Hugging Face model id.",
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", default="taste_codec_sample_10")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--accepted-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--push", action="store_true")
    return parser.parse_args()


def validate_environment(args: argparse.Namespace) -> tuple[Path, torch.device]:
    if Version(transformers.__version__) < Version("5.5.0"):
        raise RuntimeError(
            f"transformers>=5.5.0 is required, found {transformers.__version__}"
        )
    model_dir = Path(args.model_dir).expanduser().resolve()
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Taste-S config not found under {model_dir}")
    if not list(model_dir.glob("*.safetensors")):
        raise FileNotFoundError(f"Taste-S safetensors not found under {model_dir}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.limit <= 0 or args.batch_size <= 0:
        raise ValueError("--limit and --batch-size must be positive")
    return model_dir, device


def select_rows(pattern: str, limit: int, accepted_only: bool) -> list[dict]:
    paths = [Path(p) for p in sorted(glob.glob(pattern))]
    if not paths:
        raise FileNotFoundError(f"No parquet shards matched {pattern!r}")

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
    rows: list[dict] = []
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if accepted_only and not row["accepted"]:
                    continue
                audio = row.get("audio") or {}
                if not audio.get("bytes"):
                    continue
                rows.append(row)
                if len(rows) == limit:
                    print(f"Selected {limit} clips, ending at {path.name}", flush=True)
                    return rows
    raise RuntimeError(f"Only found {len(rows)} usable clips; requested {limit}")


def decode_audio(audio: dict) -> np.ndarray:
    waveform, sample_rate = sf.read(
        io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False
    )
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if waveform.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {waveform.shape}")
    if sample_rate != 16000:
        waveform = librosa.resample(
            waveform, orig_sr=sample_rate, target_sr=16000, res_type="soxr_hq"
        )
    return np.ascontiguousarray(waveform, dtype=np.float32)


class AudioFeatureDataset(Dataset):
    """Extract reference Whisper features in prefetching DataLoader workers."""

    def __init__(self, rows: list[dict], frontend) -> None:
        self.rows = rows
        self.frontend = frontend

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[int, np.ndarray, int]:
        waveform = decode_audio(self.rows[index]["audio"])
        feature, valid_length = self.frontend._extract_one(
            waveform, waveform.shape[0]
        )
        return index, feature[0].numpy(), int(valid_length)


def collate_audio_features(
    batch: list[tuple[int, np.ndarray, int]],
) -> tuple[list[int], np.ndarray, np.ndarray]:
    indices, features, lengths = zip(*batch, strict=True)
    return (
        list(indices),
        np.stack(features),
        np.asarray(lengths, dtype=np.int64),
    )


@contextlib.contextmanager
def loadable_model_dir(model_dir: Path):
    """Provide a load_eager-compatible config when the checkpoint stores a stale path."""
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    decoder = config["taste_s_decoder_config"]
    configured_path = Path(
        decoder["unit_decoder__lm_decoder_pretrained_model_name_or_path"]
    )
    if configured_path.is_dir():
        yield model_dir
        return

    decoder_base = (model_dir / "lm_decoder_base").resolve()
    if not (decoder_base / "config.json").is_file():
        raise FileNotFoundError(
            f"Neither configured decoder path {configured_path} nor {decoder_base} exists"
        )
    decoder["unit_decoder__lm_decoder_pretrained_model_name_or_path"] = str(
        decoder_base
    )
    with tempfile.TemporaryDirectory(prefix="taste-s-load-") as tmp:
        runtime_dir = Path(tmp)
        (runtime_dir / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for checkpoint in model_dir.glob("*.safetensors"):
            (runtime_dir / checkpoint.name).symlink_to(checkpoint.resolve())
        yield runtime_dir


def load_encoder(model_dir: Path, device: torch.device):
    from taste_s.models.modeling_taste_s import TasteSTokenizer

    print(f"Loading Taste-S with load_eager from {model_dir}", flush=True)
    with loadable_model_dir(model_dir) as runtime_dir:
        taste_s = TasteSTokenizer.load_eager(runtime_dir, strict=False)
    encoder = taste_s.taste_s_encoder
    encoder.streaming_ratio = 0.0
    del taste_s.taste_s_decoder
    del taste_s
    gc.collect()
    encoder.eval()
    encoder.to(device)
    print(
        f"Encoder ready on {device}: {sum(p.numel() for p in encoder.parameters()):,} params",
        flush=True,
    )
    return encoder


def encode_rows(
    rows: list[dict],
    encoder,
    text_tokenizer,
    device: torch.device,
    batch_size: int,
    frontend=None,
    empty_cache_each_batch: bool = True,
    progress_prefix: str = "",
    progress_every_batches: int = 1,
    feature_workers: int = 0,
) -> list[dict]:
    from taste.utils.whisper_frontend import WhisperFrontend

    if frontend is None:
        frontend = WhisperFrontend(
            whisper_model="cool-whisper", n_mels=80, do_pad_trim=True
        )
    encoder_config = encoder.config.taste_s_encoder_config
    expected_codebooks = encoder_config.quantizer__fsq_num_codebooks
    codebook_size = math.prod(encoder_config.quantizer__fsq_codebook_levels)
    output_rows: list[dict] = []

    feature_iterator = None
    if feature_workers > 0:
        feature_loader = DataLoader(
            AudioFeatureDataset(rows, frontend),
            batch_size=batch_size,
            shuffle=False,
            num_workers=feature_workers,
            prefetch_factor=2,
            pin_memory=False,
            collate_fn=collate_audio_features,
        )
        feature_iterator = iter(feature_loader)

    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        features = [] if feature_iterator is None else None
        feature_lengths = [] if feature_iterator is None else None
        token_tensors = []
        token_lists = []

        for row in batch_rows:
            if feature_iterator is None:
                waveform = decode_audio(row["audio"])
                feature, valid_length = frontend._extract_one(
                    waveform, waveform.shape[0]
                )
                features.append(feature[0])
                feature_lengths.append(int(valid_length))

            conditioned_text = " " + row["text"].strip()
            token_ids = text_tokenizer.encode(
                conditioned_text, add_special_tokens=False
            )
            if not token_ids or len(token_ids) >= 440:
                raise ValueError(
                    f"Invalid text token length {len(token_ids)} for {row['record_id']}"
                )
            token_lists.append(token_ids)
            token_tensors.append(torch.tensor(token_ids, dtype=torch.long))

        if feature_iterator is None:
            input_features = torch.stack(features)
            input_feature_lengths = torch.tensor(
                feature_lengths, dtype=torch.long
            )
        else:
            indices, input_features, input_feature_lengths = next(
                feature_iterator
            )
            expected_indices = list(range(start, start + len(batch_rows)))
            if indices != expected_indices:
                raise RuntimeError(
                    f"Feature order mismatch: {indices} != {expected_indices}"
                )
            input_features = torch.from_numpy(input_features)
            input_feature_lengths = torch.from_numpy(input_feature_lengths)
        input_features = input_features.to(device, non_blocking=True)
        input_feature_lengths = input_feature_lengths.to(
            device, non_blocking=True
        )
        input_text_ids = pad_sequence(
            token_tensors,
            batch_first=True,
            padding_value=text_tokenizer.pad_token_id or 0,
        ).to(device)
        input_text_lengths = torch.tensor(
            [len(ids) for ids in token_lists], dtype=torch.long, device=device
        )

        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast:
            encoded = encoder(
                input_features=input_features,
                input_features_valid_lengths=input_feature_lengths,
                encoder_attention_mask=None,
                input_text_token_ids=input_text_ids,
                input_text_token_lengths=input_text_lengths,
                decoder_attention_mask=None,
                encoder_decoder_attention_mask=None,
                return_dict=True,
                forward_asr=True,
                forward_aggregator=True,
                apply_quantization_prob=1.0,
                return_quantization_loss=False,
                return_latent_before_quantization=False,
            )
        indices = encoded.quantized_indices
        if isinstance(indices, (tuple, list)):
            indices = torch.stack(indices, dim=-1)
        indices = indices.detach().cpu()

        for batch_index, (row, token_ids) in enumerate(
            zip(batch_rows, token_lists, strict=True)
        ):
            item_indices = indices[batch_index, : len(token_ids)].to(torch.int32)
            if item_indices.ndim != 2 or item_indices.shape[1] != expected_codebooks:
                raise RuntimeError(
                    f"Unexpected codec shape {tuple(item_indices.shape)} for "
                    f"{row['record_id']}"
                )
            if item_indices.numel():
                low, high = int(item_indices.min()), int(item_indices.max())
                if low < 0 or high >= codebook_size:
                    raise RuntimeError(
                        f"Codec range [{low}, {high}] exceeds [0, {codebook_size})"
                    )
            output_rows.append(
                {
                    **row,
                    "text_token_ids": token_ids,
                    "codec_indices": item_indices.tolist(),
                    "codec_num_frames": len(token_ids),
                    "codec_num_codebooks": expected_codebooks,
                    "codec_codebook_size": codebook_size,
                    "codec_model": DEFAULT_MODEL_ID,
                    "text_tokenizer": DEFAULT_TOKENIZER_ID,
                    "codec_conditioning": "external_text_non_streaming",
                }
            )
        batch_number = start // batch_size + 1
        if (
            batch_number % progress_every_batches == 0
            or len(output_rows) == len(rows)
        ):
            print(
                f"{progress_prefix}Encoded {len(output_rows)}/{len(rows)} clips",
                flush=True,
            )

        del encoded, indices, input_features, input_text_ids
        if device.type == "cuda" and empty_cache_each_batch:
            torch.cuda.empty_cache()

    return output_rows


def build_dataset(rows: list[dict]) -> Dataset:
    features = Features(
        {
            "audio": Audio(sampling_rate=24000),
            "text": Value("string"),
            "record_id": Value("string"),
            "seg_index": Value("int32"),
            "source": Value("string"),
            "cer": Value("float32"),
            "accepted": Value("bool"),
            "duration": Value("float32"),
            "lufs_after": Value("float32"),
            "speaker": Value("string"),
            "text_token_ids": Sequence(Value("int32")),
            "codec_indices": Sequence(Sequence(Value("int32"))),
            "codec_num_frames": Value("int32"),
            "codec_num_codebooks": Value("int32"),
            "codec_codebook_size": Value("int32"),
            "codec_model": Value("string"),
            "text_tokenizer": Value("string"),
            "codec_conditioning": Value("string"),
        }
    )
    return Dataset.from_list(rows, features=features)


def main() -> None:
    args = parse_args()
    model_dir, device = validate_environment(args)
    rows = select_rows(args.input_glob, args.limit, args.accepted_only)

    text_tokenizer = AutoTokenizer.from_pretrained(args.text_tokenizer, use_fast=True)
    if len(text_tokenizer) != 262144:
        raise RuntimeError(
            f"Expected the Gemma 4 vocabulary size 262144, got {len(text_tokenizer)}"
        )
    encoder = load_encoder(model_dir, device)
    encoded_rows = encode_rows(
        rows, encoder, text_tokenizer, device, args.batch_size
    )
    dataset = build_dataset(encoded_rows)

    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{output_dir} already exists; pass --overwrite to replace it"
            )
        shutil.rmtree(output_dir)
    dataset.save_to_disk(output_dir)
    print(dataset, flush=True)
    print(f"Saved local dataset to {output_dir.resolve()}", flush=True)

    if args.push:
        dataset.push_to_hub(
            args.repo_id,
            split="train",
            token=True,
            commit_message=f"Add {len(dataset)} Taste-S codec samples",
        )
        print(
            f"Uploaded {len(dataset)} rows to "
            f"https://huggingface.co/datasets/{args.repo_id}",
            flush=True,
        )


if __name__ == "__main__":
    main()
