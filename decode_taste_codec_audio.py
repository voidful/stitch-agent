#!/usr/bin/env python3
"""Decode interleaved Gemma text/Taste codec tokens into waveform audio."""

from __future__ import annotations

import argparse
import gc
import glob
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torchaudio.compliance import kaldi
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "IntelliGen" / "src"))

from extract_taste_codec_sample import decode_audio, loadable_model_dir  # noqa: E402
from taste_s.models.modeling_taste_s import TasteSTokenizer  # noqa: E402


BASE_VOCAB_SIZE = 262_144
NUM_CODEBOOKS = 16
CODEBOOK_SIZE = 6_561


@dataclass
class SpeechSegment:
    text: str
    text_ids: list[int]
    taste_indices: list[list[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="inference_weather_e4b.json")
    parser.add_argument("--tokenizer", default="ckpt_e4b_taste_codec_sft_36k")
    parser.add_argument("--taste-model", default="taste-s-en-zhtw-small-gemma4")
    parser.add_argument(
        "--campplus", default="third_party/CosyVoice2-0.5B/campplus.onnx"
    )
    parser.add_argument(
        "--reference-glob", default="tts_hub/data/train-*.parquet"
    )
    parser.add_argument("--reference-speaker", default="hung_yi_lee")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-unit-text-ratio", type=float, default=15.0)
    parser.add_argument("--silence-ms", type=int, default=350)
    parser.add_argument("--output-prefix", default="inference_weather_e4b_taste")
    return parser.parse_args()


def find_sequence(values: list[int], pattern: list[int], start: int = 0) -> int:
    for index in range(start, len(values) - len(pattern) + 1):
        if values[index : index + len(pattern)] == pattern:
            return index
    return -1


def extract_speech_segments(
    tokenizer, raw_output: str, strict: bool = True
) -> list[SpeechSegment]:
    generated_ids = tokenizer.encode(raw_output, add_special_tokens=False)
    round_trip = tokenizer.decode(generated_ids, skip_special_tokens=False)
    if round_trip != raw_output:
        raise ValueError("The raw model output did not round-trip through the tokenizer")

    say_start_ids = tokenizer.encode("<SAY>", add_special_tokens=False)
    say_end_ids = tokenizer.encode("</SAY>", add_special_tokens=False)
    segments: list[SpeechSegment] = []
    cursor = 0
    while True:
        say_start = find_sequence(generated_ids, say_start_ids, cursor)
        if say_start < 0:
            break
        content_start = say_start + len(say_start_ids)
        say_end = find_sequence(generated_ids, say_end_ids, content_start)
        if say_end < 0:
            if strict:
                raise ValueError(f"Unclosed <SAY> segment at token offset {say_start}")
            content_end = len(generated_ids)
        else:
            content_end = say_end

        content = generated_ids[content_start:content_end]
        text_ids: list[int] = []
        taste_indices: list[list[int]] = []
        position = 0
        while position < len(content):
            text_id = content[position]
            if text_id >= BASE_VOCAB_SIZE:
                if strict:
                    raise ValueError(
                        f"Expected a text token at SAY offset {position}, got id {text_id}"
                    )
                break
            frame_ids = content[position + 1 : position + 1 + NUM_CODEBOOKS]
            if len(frame_ids) != NUM_CODEBOOKS:
                if strict:
                    raise ValueError(f"Truncated codec frame at SAY offset {position}")
                break
            codebooks = [
                (token_id - BASE_VOCAB_SIZE) // CODEBOOK_SIZE
                if token_id >= BASE_VOCAB_SIZE
                else -1
                for token_id in frame_ids
            ]
            if codebooks != list(range(NUM_CODEBOOKS)):
                if strict:
                    raise ValueError(
                        f"Invalid codec codebook order at SAY offset {position}: {codebooks}"
                    )
                break
            indices = [
                (token_id - BASE_VOCAB_SIZE) % CODEBOOK_SIZE
                for token_id in frame_ids
            ]
            text_ids.append(text_id)
            taste_indices.append(indices)
            position += 1 + NUM_CODEBOOKS

        if text_ids:
            segments.append(
                SpeechSegment(
                    text=tokenizer.decode(text_ids, skip_special_tokens=False),
                    text_ids=text_ids,
                    taste_indices=taste_indices,
                )
            )
        if say_end < 0:
            break
        cursor = say_end + len(say_end_ids)

    if not segments:
        raise ValueError("No <SAY> segments were found in the model output")
    return segments


def load_reference_audio(
    parquet_glob: str, speaker: str
) -> tuple[np.ndarray, dict]:
    paths = [Path(path) for path in sorted(glob.glob(parquet_glob))]
    if not paths:
        raise FileNotFoundError(f"No parquet files matched {parquet_glob!r}")
    columns = ["audio", "text", "record_id", "seg_index", "accepted", "speaker"]
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if not row["accepted"] or row["speaker"] != speaker:
                    continue
                if not (row.get("audio") or {}).get("bytes"):
                    continue
                waveform = decode_audio(row["audio"])
                metadata = {
                    "parquet": str(path.resolve()),
                    "speaker": row["speaker"],
                    "record_id": row["record_id"],
                    "seg_index": row["seg_index"],
                    "text": row["text"],
                    "duration_seconds": len(waveform) / 16_000,
                }
                return waveform, metadata
    raise RuntimeError(f"No accepted reference audio found for speaker {speaker!r}")


def extract_speaker_embedding(waveform: np.ndarray, campplus_path: Path) -> torch.Tensor:
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        str(campplus_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    speech = torch.from_numpy(waveform).float().unsqueeze(0)
    features = kaldi.fbank(
        speech,
        num_mel_bins=80,
        dither=0,
        sample_frequency=16_000,
    )
    features = features - features.mean(dim=0, keepdim=True)
    embedding = session.run(
        None,
        {session.get_inputs()[0].name: features.unsqueeze(0).numpy()},
    )[0]
    embedding_tensor = torch.from_numpy(embedding).float().flatten()
    if embedding_tensor.numel() != 192:
        raise ValueError(
            f"Expected a 192-dim CamP++ embedding, got {embedding_tensor.shape}"
        )
    return embedding_tensor


def load_taste_decoder(model_dir: Path, device: torch.device):
    print(f"Loading Taste-S with load_eager from {model_dir}", flush=True)
    with loadable_model_dir(model_dir) as runtime_dir:
        taste_s = TasteSTokenizer.load_eager(runtime_dir, strict=False)

    quantizer = taste_s.taste_s_encoder.quantizer
    decoder = taste_s.taste_s_decoder
    del taste_s
    gc.collect()

    quantizer.eval().to(device)
    decoder.eval().to(device)
    print(
        f"Taste decoder ready on {device}: "
        f"{sum(p.numel() for p in decoder.parameters()):,} decoder params",
        flush=True,
    )
    return quantizer, decoder


@torch.no_grad()
def decode_segment(
    segment: SpeechSegment,
    quantizer,
    decoder,
    speaker_embedding: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[np.ndarray, int, int]:
    text_ids = torch.tensor(segment.text_ids, dtype=torch.long, device=device).unsqueeze(0)
    taste_indices = torch.tensor(
        segment.taste_indices, dtype=torch.long, device=device
    ).unsqueeze(0)
    speaker_embeds = speaker_embedding.to(device).unsqueeze(0)

    text_vocab_size = decoder.unit_decoder.lm_decoder.model.embed_tokens.num_embeddings
    if int(text_ids.max()) >= text_vocab_size:
        raise ValueError(
            f"Text id {int(text_ids.max())} exceeds Taste decoder vocab {text_vocab_size}"
        )

    autocast_enabled = device.type == "cuda"
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16 if autocast_enabled else torch.float32,
        enabled=autocast_enabled,
    ):
        codes = quantizer.fsq.indices_to_codes(taste_indices)
        speech_embeds = quantizer.project_out(codes)
        generated_units, generated_unit_lengths = (
            decoder.unit_decoder.generate_one_sample(
                taste_text_token_ids=text_ids,
                taste_speech_embeds=speech_embeds,
                speaker_embeds=speaker_embeds,
                target_unit_ids=torch.empty(1, 0, dtype=torch.long, device=device),
                target_unit_lengths=torch.zeros(1, dtype=torch.long, device=device),
                sampling_top_k=args.top_k,
                sampling_top_p=args.top_p,
                temperature=args.temperature,
                repetition_penalty=getattr(args, "repetition_penalty", 1.0),
                max_unit_text_ratio=args.max_unit_text_ratio,
                use_text_only=getattr(args, "use_text_only", False),
            )
        )
        waveform, sample_rate = decoder.vocoder.inference(
            generated_units, generated_unit_lengths, speaker_embeds
        )

    waveform_np = waveform.detach().float().cpu().squeeze().numpy()
    waveform_np = np.asarray(waveform_np, dtype=np.float32)
    if waveform_np.ndim != 1 or not np.isfinite(waveform_np).all():
        raise ValueError(f"Taste returned an invalid waveform with shape {waveform_np.shape}")
    peak = float(np.max(np.abs(waveform_np), initial=0.0))
    if peak > 0.99:
        waveform_np *= 0.98 / peak
    return waveform_np, int(sample_rate), int(generated_unit_lengths[0].item())


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.silence_ms < 0:
        raise ValueError("silence-ms must be non-negative")

    input_path = Path(args.input).expanduser().resolve()
    tokenizer_path = Path(args.tokenizer).expanduser().resolve()
    taste_model_path = Path(args.taste_model).expanduser().resolve()
    campplus_path = Path(args.campplus).expanduser().resolve()
    if not campplus_path.is_file():
        raise FileNotFoundError(f"CamP++ model not found: {campplus_path}")

    inference_result = json.loads(input_path.read_text(encoding="utf-8"))
    print(f"Loading interleaved tokenizer from {tokenizer_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    segments = extract_speech_segments(tokenizer, inference_result["raw_output"])
    print(
        "Parsed SAY segments: "
        + ", ".join(
            f"{index + 1}={len(segment.text_ids)} frames"
            for index, segment in enumerate(segments)
        ),
        flush=True,
    )
    del tokenizer
    gc.collect()

    reference_audio, reference_metadata = load_reference_audio(
        args.reference_glob, args.reference_speaker
    )
    speaker_embedding = extract_speaker_embedding(reference_audio, campplus_path)
    print(
        f"Reference speaker: {reference_metadata['speaker']} "
        f"({reference_metadata['duration_seconds']:.2f}s), "
        f"CamP++ norm={speaker_embedding.norm().item():.4f}",
        flush=True,
    )

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    quantizer, decoder = load_taste_decoder(taste_model_path, device)

    output_prefix = Path(args.output_prefix).expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    reference_path = output_prefix.with_name(output_prefix.name + "_reference.wav")
    sf.write(reference_path, reference_audio, 16_000, subtype="PCM_16")

    waveforms: list[np.ndarray] = []
    sample_rate: int | None = None
    output_segments: list[dict] = []
    for index, segment in enumerate(segments, start=1):
        started = time.perf_counter()
        waveform, current_rate, unit_count = decode_segment(
            segment,
            quantizer,
            decoder,
            speaker_embedding,
            device,
            args,
        )
        elapsed = time.perf_counter() - started
        if sample_rate is not None and current_rate != sample_rate:
            raise ValueError(
                f"Sample rate changed between segments: {sample_rate} -> {current_rate}"
            )
        sample_rate = current_rate
        segment_path = output_prefix.with_name(
            output_prefix.name + f"_say{index}.wav"
        )
        sf.write(segment_path, waveform, sample_rate, subtype="PCM_16")
        duration = len(waveform) / sample_rate
        rms = float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64)))
        print(
            f"SAY {index}: {duration:.2f}s, {unit_count} units, "
            f"RMS={rms:.4f}, decoded in {elapsed:.2f}s -> {segment_path}",
            flush=True,
        )
        waveforms.append(waveform)
        output_segments.append(
            {
                "index": index,
                "text": segment.text,
                "frames": len(segment.text_ids),
                "units": unit_count,
                "sample_rate": sample_rate,
                "duration_seconds": duration,
                "rms": rms,
                "decode_seconds": elapsed,
                "path": str(segment_path),
            }
        )

    assert sample_rate is not None
    silence = np.zeros(round(sample_rate * args.silence_ms / 1000), dtype=np.float32)
    combined_parts: list[np.ndarray] = []
    for index, waveform in enumerate(waveforms):
        if index:
            combined_parts.append(silence)
        combined_parts.append(waveform)
    combined = np.concatenate(combined_parts)
    combined_path = output_prefix.with_name(output_prefix.name + "_combined.wav")
    sf.write(combined_path, combined, sample_rate, subtype="PCM_16")

    metadata = {
        "source_inference": str(input_path),
        "taste_model": str(taste_model_path),
        "reference": {**reference_metadata, "path": str(reference_path)},
        "segments": output_segments,
        "combined": {
            "path": str(combined_path),
            "sample_rate": sample_rate,
            "duration_seconds": len(combined) / sample_rate,
            "silence_ms": args.silence_ms,
        },
        "sampling": {
            "seed": args.seed,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "temperature": args.temperature,
            "max_unit_text_ratio": args.max_unit_text_ratio,
        },
    }
    metadata_path = output_prefix.with_name(output_prefix.name + "_metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Combined: {len(combined) / sample_rate:.2f}s at {sample_rate} Hz "
        f"-> {combined_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
