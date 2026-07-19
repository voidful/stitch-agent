from __future__ import annotations

import gc
import os
import queue
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
from transformers.generation.stopping_criteria import (
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.generation.logits_process import (
    LogitsProcessor,
    LogitsProcessorList,
)
from transformers.generation.configuration_utils import CompileConfig
from transformers.generation.streamers import BaseStreamer

from decode_taste_codec_audio import (
    BASE_VOCAB_SIZE,
    CODEBOOK_SIZE,
    NUM_CODEBOOKS,
    SpeechSegment,
    decode_segment,
    extract_speaker_embedding,
    extract_speech_segments,
    load_reference_audio,
    load_taste_decoder,
)
from infer_codec_chat import SYSTEM_PROMPT, StopOnTokenSequence, analyze_speech
from webdemo.pcm_protocol import (
    PCM_PACKET_MILLISECONDS,
    pcm_packet_count,
)
from webdemo.tools import execute_tool_call, model_tools_json, parse_tool_calls


ROOT = Path(__file__).resolve().parents[1]
SOPR_RE = re.compile(r"\[SOPR\](.*?)\[EOPR\]", re.DOTALL)


@dataclass
class RuntimePaths:
    llm: Path
    processor: Path
    taste: Path
    campplus: Path
    reference_glob: str
    output: Path


@dataclass
class TurnSettings:
    max_new_tokens: int = 2_048
    seed: int = 0
    top_k: int = 25
    top_p: float = 0.8
    temperature: float = 1.0
    max_unit_text_ratio: float = 15.0
    silence_ms: int = 350
    fast_live: bool = False

    @classmethod
    def from_payload(cls, payload: dict | None) -> "TurnSettings":
        payload = payload or {}
        settings = cls(
            max_new_tokens=int(payload.get("maxNewTokens", 2_048)),
            seed=int(payload.get("seed", 0)),
            top_k=int(payload.get("topK", 25)),
            top_p=float(payload.get("topP", 0.8)),
            temperature=float(payload.get("temperature", 1.0)),
            max_unit_text_ratio=float(payload.get("maxUnitTextRatio", 15.0)),
            silence_ms=int(payload.get("silenceMs", 350)),
            fast_live=bool(payload.get("fastLive", False)),
        )
        settings.max_new_tokens = min(max(settings.max_new_tokens, 256), 4_096)
        settings.seed = min(max(settings.seed, 0), 2_147_483_647)
        settings.top_k = min(max(settings.top_k, 1), 100)
        settings.top_p = min(max(settings.top_p, 0.05), 1.0)
        settings.temperature = min(max(settings.temperature, 0.1), 2.0)
        settings.max_unit_text_ratio = min(
            max(settings.max_unit_text_ratio, 5.0), 25.0
        )
        settings.silence_ms = min(max(settings.silence_ms, 0), 2_000)
        return settings


def default_paths() -> RuntimePaths:
    return RuntimePaths(
        llm=Path(
            os.environ.get(
                "DEMO_LLM_MODEL", ROOT / "ckpt_e4b_taste_codec_sft_36k"
            )
        ).expanduser().resolve(),
        processor=Path(
            os.environ.get(
                "DEMO_GEMMA_PROCESSOR", ROOT / "gemma4_e4b_stitch_zh_bf16"
            )
        ).expanduser().resolve(),
        taste=Path(
            os.environ.get(
                "DEMO_TASTE_MODEL", ROOT / "taste-s-en-zhtw-small-gemma4"
            )
        ).expanduser().resolve(),
        campplus=Path(
            os.environ.get(
                "DEMO_CAMPPLUS",
                ROOT / "third_party" / "CosyVoice2-0.5B" / "campplus.onnx",
            )
        ).expanduser().resolve(),
        reference_glob=os.environ.get(
            "DEMO_REFERENCE_GLOB", str(ROOT / "tts_hub" / "data" / "train-*.parquet")
        ),
        output=Path(
            os.environ.get("DEMO_OUTPUT_DIR", ROOT / "webdemo" / "generated")
        ).expanduser().resolve(),
    )


class StopOnEvent(StoppingCriteria):
    def __init__(self, event: threading.Event) -> None:
        self.event = event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.event.is_set()


class StopAfterGeneratedTokens(StoppingCriteria):
    def __init__(self, generation_start: int, token_count: int) -> None:
        self.stop_length = generation_start + token_count

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return int(input_ids.shape[-1]) >= self.stop_length


class StopOnDecodedText(StoppingCriteria):
    """Stop on markup whose tokenization changes with left-side context."""

    def __init__(
        self,
        tokenizer,
        text: str,
        generation_start: int,
        lookback_tokens: int = 64,
    ) -> None:
        self.tokenizer = tokenizer
        self.text = text
        self.generation_start = generation_start
        self.lookback_tokens = lookback_tokens

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        generated = input_ids[0, self.generation_start :]
        if generated.numel() == 0:
            return False
        tail = generated[-self.lookback_tokens :].tolist()
        decoded = self.tokenizer.decode(tail, skip_special_tokens=False)
        return self.text in decoded


class ForcedCodecSpeech(LogitsProcessor):
    """Force trusted tool speech text while Gemma predicts each codec slot."""

    def __init__(
        self,
        tokenizer,
        segments: list[str],
        generation_start: int,
    ) -> None:
        self.generation_start = generation_start
        self.steps: list[tuple[int, int]] = []
        say_start_ids = tokenizer.encode("<SAY>", add_special_tokens=False)
        say_end_ids = tokenizer.encode("</SAY>", add_special_tokens=False)
        turn_end_ids = tokenizer.encode("<turn|>", add_special_tokens=False)
        for segment in segments:
            text_ids = tokenizer.encode(segment.strip(), add_special_tokens=False)
            if not text_ids:
                continue
            if any(token_id >= BASE_VOCAB_SIZE for token_id in text_ids):
                raise ValueError("Tool speech text contains a codec token")
            self._force_tokens(say_start_ids)
            for text_id in text_ids:
                self.steps.append((text_id, text_id + 1))
                for codebook in range(NUM_CODEBOOKS):
                    start = BASE_VOCAB_SIZE + codebook * CODEBOOK_SIZE
                    self.steps.append((start, start + CODEBOOK_SIZE))
            self._force_tokens(say_end_ids)
        if not self.steps:
            raise ValueError("Forced tool speech requires at least one text token")
        self._force_tokens(turn_end_ids)

    @property
    def required_tokens(self) -> int:
        return len(self.steps)

    def _force_tokens(self, token_ids: list[int]) -> None:
        self.steps.extend((token_id, token_id + 1) for token_id in token_ids)

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        position = int(input_ids.shape[-1]) - self.generation_start
        if position < 0 or position >= len(self.steps):
            raise RuntimeError(
                f"Forced codec speech position {position} is out of range"
            )
        start, end = self.steps[position]
        if start < 0 or end > scores.shape[-1]:
            raise RuntimeError(
                f"Forced codec range [{start}, {end}) exceeds vocab "
                f"{scores.shape[-1]}"
            )
        allowed = scores[:, start:end].clone()
        scores.fill_(float("-inf"))
        scores[:, start:end] = allowed
        return scores


class TokenQueueStreamer(BaseStreamer):
    """Expose generated token ids without waiting for tokenizer word boundaries."""

    _END = object()

    def __init__(self) -> None:
        self.queue: queue.Queue[int | object] = queue.Queue()
        self._skip_prompt = True

    def put(self, value) -> None:
        if self._skip_prompt:
            self._skip_prompt = False
            return
        for token_id in value.detach().cpu().reshape(-1).tolist():
            self.queue.put(int(token_id))

    def end(self) -> None:
        self.queue.put(self._END)

    def __iter__(self):
        while True:
            item = self.queue.get()
            if item is self._END:
                return
            yield int(item)


def apply_edge_fade(
    waveform: np.ndarray,
    sample_rate: int,
    fade_ms: float = 10.0,
) -> np.ndarray:
    """Remove clicks when independently decoded sentence waveforms meet."""
    fade_samples = min(
        round(sample_rate * fade_ms / 1000),
        waveform.size // 2,
    )
    if fade_samples < 2:
        return waveform
    result = waveform.copy()
    phase = np.linspace(0.0, np.pi / 2, fade_samples, dtype=np.float32)
    ramp = np.sin(phase) ** 2
    result[:fade_samples] *= ramp
    result[-fade_samples:] *= ramp[::-1]
    return result


class StreamingSayChunker:
    """Validate complete codec frames and emit short Taste-ready speech chunks."""

    def __init__(
        self,
        tokenizer,
        min_chunk_frames: int = 4,
        max_chunk_frames: int = 6,
    ) -> None:
        if min_chunk_frames < 1 or max_chunk_frames < min_chunk_frames:
            raise ValueError("Invalid SAY chunk frame bounds")
        self.tokenizer = tokenizer
        self.min_chunk_frames = min_chunk_frames
        self.max_chunk_frames = max_chunk_frames
        self.say_start_ids = tokenizer.encode("<SAY>", add_special_tokens=False)
        self.say_end_ids = tokenizer.encode("</SAY>", add_special_tokens=False)
        self._outside_tail: list[int] = []
        self._pending: list[int] = []
        self._text_ids: list[int] = []
        self._taste_indices: list[list[int]] = []
        self.in_say = False
        self.invalid_frames = 0

    def feed(self, token_id: int) -> list[SpeechSegment]:
        if not self.in_say:
            self._outside_tail.append(token_id)
            keep = max(len(self.say_start_ids), 1)
            self._outside_tail = self._outside_tail[-keep:]
            if self._outside_tail[-len(self.say_start_ids) :] == self.say_start_ids:
                self.in_say = True
                self._pending.clear()
                self._text_ids.clear()
                self._taste_indices.clear()
            return []

        self._pending.append(token_id)
        if self._pending[-len(self.say_end_ids) :] == self.say_end_ids:
            del self._pending[-len(self.say_end_ids) :]
            chunks = self._consume_frames()
            final = self._flush()
            if final is not None:
                chunks.append(final)
            self.in_say = False
            self._outside_tail.clear()
            self._pending.clear()
            return chunks
        return self._consume_frames()

    def finish(self) -> list[SpeechSegment]:
        chunks = self._consume_frames()
        final = self._flush()
        if final is not None:
            chunks.append(final)
        return chunks

    def _consume_frames(self) -> list[SpeechSegment]:
        chunks: list[SpeechSegment] = []
        frame_width = 1 + NUM_CODEBOOKS
        while len(self._pending) >= frame_width:
            frame = self._pending[:frame_width]
            text_id = frame[0]
            codec_ids = frame[1:]
            codebooks = [
                (token_id - BASE_VOCAB_SIZE) // CODEBOOK_SIZE
                if token_id >= BASE_VOCAB_SIZE
                else -1
                for token_id in codec_ids
            ]
            if text_id >= BASE_VOCAB_SIZE or codebooks != list(range(NUM_CODEBOOKS)):
                self.invalid_frames += 1
                self._pending.pop(0)
                continue

            del self._pending[:frame_width]
            self._text_ids.append(text_id)
            self._taste_indices.append(
                [
                    (token_id - BASE_VOCAB_SIZE) % CODEBOOK_SIZE
                    for token_id in codec_ids
                ]
            )
            if self._should_flush():
                chunks.append(self._flush())
        return chunks

    def _should_flush(self) -> bool:
        frame_count = len(self._text_ids)
        if frame_count >= self.max_chunk_frames:
            return True
        if frame_count < self.min_chunk_frames:
            return False
        text = self.tokenizer.decode(
            self._text_ids, skip_special_tokens=False
        ).rstrip()
        return text.endswith(("，", "。", "！", "？", "；", ",", ".", "!", "?", ";"))

    def _flush(self) -> SpeechSegment | None:
        if not self._text_ids:
            return None
        segment = SpeechSegment(
            text=self.tokenizer.decode(
                self._text_ids, skip_special_tokens=False
            ),
            text_ids=list(self._text_ids),
            taste_indices=[list(values) for values in self._taste_indices],
        )
        self._text_ids.clear()
        self._taste_indices.clear()
        return segment


class DemoRuntime:
    def __init__(self) -> None:
        self.paths = default_paths()
        self.llm_device = torch.device(os.environ.get("DEMO_LLM_DEVICE", "cuda:0"))
        default_taste_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        self.taste_device = torch.device(
            os.environ.get("DEMO_TASTE_DEVICE", default_taste_device)
        )
        default_codec_device = (
            "cuda:2" if torch.cuda.device_count() > 2 else str(self.llm_device)
        )
        self.codec_llm_device = torch.device(
            os.environ.get("DEMO_CODEC_LLM_DEVICE", default_codec_device)
        )
        self.codec_llm_path = Path(
            os.environ.get(
                "DEMO_CODEC_LLM_MODEL",
                ROOT / "ckpt_e2b_taste_codec_sft_36k",
            )
        ).expanduser().resolve()
        self.codec_llm_enabled = os.environ.get("DEMO_CODEC_LLM_ENABLED", "1") != "0"
        self.reference_speaker = os.environ.get(
            "DEMO_REFERENCE_SPEAKER", "hung_yi_lee"
        )
        self.max_prompt_tokens = int(os.environ.get("DEMO_MAX_PROMPT_TOKENS", "8192"))
        self.max_history_messages = int(
            os.environ.get("DEMO_MAX_HISTORY_MESSAGES", "8")
        )
        self.max_tool_rounds = int(os.environ.get("DEMO_MAX_TOOL_ROUNDS", "3"))
        self.restricted_codec_projection = (
            os.environ.get("DEMO_RESTRICTED_CODEC_PROJECTION", "0") != "0"
        )
        self.codec_restricted_projection = (
            os.environ.get("DEMO_CODEC_RESTRICTED_PROJECTION", "1") != "0"
        )
        self.llm_cache_implementation = (
            os.environ.get("DEMO_LLM_CACHE_IMPLEMENTATION", "").strip()
            or None
        )
        if self.llm_cache_implementation not in {
            None,
            "dynamic",
            "static",
            "hybrid",
            "sliding_window",
        }:
            raise ValueError(
                "DEMO_LLM_CACHE_IMPLEMENTATION must be dynamic, static, "
                "hybrid, or sliding_window"
            )
        self.static_prompt_length = (
            int(os.environ.get("DEMO_LLM_STATIC_PROMPT_LENGTH", "1536"))
            if self.llm_cache_implementation
            in {"static", "hybrid", "sliding_window"}
            else None
        )
        self.llm_compile_config = (
            CompileConfig(dynamic=False, mode="reduce-overhead")
            if self.llm_cache_implementation
            in {"static", "hybrid", "sliding_window"}
            else None
        )
        self.tokenizer = None
        self.processor = None
        self.model = None
        self.codec_model = None
        self.quantizer = None
        self.decoder = None
        self.speaker_embedding = None
        self.reference_metadata: dict = {}
        self._state = "not_loaded"
        self._detail = "等待模型載入"
        self._error: str | None = None
        self._loaded_at: float | None = None
        self._llm_warmup_seconds: float | None = None
        self._llm_warmup_prompt_tokens: list[int] | None = None
        self._state_lock = threading.Lock()
        self._llm_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="gemma-runtime",
        )
        self._taste_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="taste-runtime",
        )
        self._codec_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="codec-runtime",
        )

    def _set_state(self, state: str, detail: str, error: str | None = None) -> None:
        with self._state_lock:
            self._state = state
            self._detail = detail
            self._error = error
        print(f"[runtime] {state}: {detail}", flush=True)

    @property
    def ready(self) -> bool:
        return self._state == "ready"

    def status(self) -> dict:
        with self._state_lock:
            state = self._state
            detail = self._detail
            error = self._error
        gpu = []
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                gpu.append(
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "allocatedGiB": round(
                            torch.cuda.memory_allocated(index) / (1024**3), 2
                        ),
                    }
                )
        return {
            "state": state,
            "detail": detail,
            "error": error,
            "ready": state == "ready",
            "llmDevice": str(self.llm_device),
            "tasteDevice": str(self.taste_device),
            "codecLlmDevice": (
                str(self.codec_llm_device) if self.codec_model is not None else None
            ),
            "llmModel": self.paths.llm.name,
            "codecLlmModel": (
                self.codec_llm_path.name if self.codec_model is not None else None
            ),
            "processorModel": self.paths.processor.name,
            "tasteModel": self.paths.taste.name,
            "referenceSpeaker": self.reference_speaker,
            "restrictedCodecProjection": self.restricted_codec_projection,
            "codecRestrictedProjection": self.codec_restricted_projection,
            "llmCacheImplementation": self.llm_cache_implementation or "dynamic",
            "llmCompileDynamic": (
                self.llm_compile_config.dynamic
                if self.llm_compile_config is not None
                else False
            ),
            "staticPromptLength": self.static_prompt_length,
            "llmWarmupSeconds": self._llm_warmup_seconds,
            "llmWarmupPromptTokens": self._llm_warmup_prompt_tokens,
            "loadedAt": self._loaded_at,
            "gpus": gpu,
        }

    def load(self) -> None:
        if self._state in {"loading", "ready"}:
            return
        try:
            self._validate_environment()
            self.paths.output.mkdir(parents=True, exist_ok=True)

            self._set_state("loading", "載入 Gemma tokenizer")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.paths.llm, local_files_only=True
            )

            self._set_state("loading", "載入 Gemma 4 audio processor")
            self.processor = AutoProcessor.from_pretrained(
                self.paths.processor, local_files_only=True
            )
            processor_audio_id = int(self.processor.audio_token_id)
            tokenizer_audio_id = int(
                self.tokenizer.convert_tokens_to_ids(self.processor.audio_token)
            )
            if processor_audio_id != tokenizer_audio_id:
                raise ValueError(
                    "Audio token id changed after codec vocabulary expansion: "
                    f"{processor_audio_id} != {tokenizer_audio_id}"
                )
            self.processor.tokenizer = self.tokenizer
            self.processor.chat_template = self.tokenizer.chat_template

            self._set_state(
                "loading", f"載入 {self.paths.llm.name} 至 {self.llm_device}"
            )
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.paths.llm,
                dtype=torch.bfloat16,
                attn_implementation=os.environ.get("DEMO_LLM_ATTN", "sdpa"),
                device_map={"": str(self.llm_device)},
                low_cpu_mem_usage=True,
                local_files_only=True,
            ).eval()
            if self.codec_llm_enabled:
                self._set_state(
                    "loading",
                    f"載入 {self.codec_llm_path.name} 至 {self.codec_llm_device}",
                )
                self.codec_model = AutoModelForImageTextToText.from_pretrained(
                    self.codec_llm_path,
                    dtype=torch.bfloat16,
                    attn_implementation=os.environ.get(
                        "DEMO_CODEC_LLM_ATTN",
                        os.environ.get("DEMO_LLM_ATTN", "sdpa"),
                    ),
                    device_map={"": str(self.codec_llm_device)},
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                ).eval()

            self._set_state("loading", "讀取參考聲音")
            reference_audio, self.reference_metadata = load_reference_audio(
                self.paths.reference_glob, self.reference_speaker
            )
            if (
                self.codec_model is not None
                and os.environ.get("DEMO_CODEC_LLM_WARMUP", "1") != "0"
            ):
                self._set_state("loading", "預熱 E2B codec sidecar")
                self._codec_executor.submit(
                    self._warm_codec_llm,
                    reference_audio,
                ).result()
            if (
                self.llm_cache_implementation
                in {"static", "hybrid", "sliding_window"}
                and os.environ.get("DEMO_LLM_WARMUP", "1") != "0"
            ):
                self._set_state("loading", "編譯 Gemma static-cache decode graph")
                try:
                    self._llm_executor.submit(
                        self._warm_llm_decoder,
                        reference_audio,
                    ).result()
                except Exception as exc:
                    print(
                        "[runtime] Gemma compile warmup failed; "
                        f"falling back to dynamic cache: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    self.llm_cache_implementation = None
                    self.llm_compile_config = None
                    self.static_prompt_length = None

            self._set_state("loading", "抽取參考聲線 CamP++ embedding")
            self.speaker_embedding = extract_speaker_embedding(
                reference_audio, self.paths.campplus
            )

            self._set_state("loading", f"載入 Taste decoder 至 {self.taste_device}")
            self.quantizer, self.decoder = load_taste_decoder(
                self.paths.taste, self.taste_device
            )
            self.speaker_embedding = self.speaker_embedding.to(self.taste_device)
            if os.environ.get("DEMO_TASTE_WARMUP", "1") != "0":
                self._set_state("loading", "預熱 Taste 串流解碼")
                self._taste_executor.submit(self._warm_taste_decoder).result()
            self._loaded_at = time.time()
            self._set_state("ready", "Gemma 與 Taste 已就緒")
        except Exception as exc:
            self._set_state("error", "模型載入失敗", f"{type(exc).__name__}: {exc}")
            raise

    def _validate_environment(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("The demo requires CUDA")
        devices = [self.llm_device, self.taste_device]
        if self.codec_llm_enabled:
            devices.append(self.codec_llm_device)
        for device in devices:
            if device.type != "cuda":
                raise ValueError(f"Only CUDA devices are supported, got {device}")
            index = device.index or 0
            if index >= torch.cuda.device_count():
                raise ValueError(
                    f"Requested {device}, but only {torch.cuda.device_count()} GPUs exist"
                )
        if not self.paths.llm.is_dir():
            raise FileNotFoundError(f"LLM checkpoint not found: {self.paths.llm}")
        if not self.paths.processor.is_dir():
            raise FileNotFoundError(
                f"Gemma processor checkpoint not found: {self.paths.processor}"
            )
        if not self.paths.taste.is_dir():
            raise FileNotFoundError(f"Taste checkpoint not found: {self.paths.taste}")
        if self.codec_llm_enabled and not self.codec_llm_path.is_dir():
            raise FileNotFoundError(
                f"Codec LLM checkpoint not found: {self.codec_llm_path}"
            )
        if not self.paths.campplus.is_file():
            raise FileNotFoundError(f"CamP++ checkpoint not found: {self.paths.campplus}")

    def _warm_taste_decoder(self) -> None:
        text_ids = self.tokenizer.encode(
            "好的，我現在就幫您處理。",
            add_special_tokens=False,
        )
        segment = SpeechSegment(
            text="好。",
            text_ids=text_ids,
            taste_indices=[[0] * NUM_CODEBOOKS for _ in text_ids],
        )
        args = SimpleNamespace(
            top_k=1,
            top_p=1.0,
            temperature=1.0,
            max_unit_text_ratio=8.0,
        )
        taste_index = self.taste_device.index or 0
        torch.cuda.default_generators[taste_index].manual_seed(0)
        decode_segment(
            segment,
            self.quantizer,
            self.decoder,
            self.speaker_embedding,
            self.taste_device,
            args,
        )

    def _generation_cache_kwargs(self) -> dict[str, Any]:
        if self.llm_cache_implementation is None:
            return {}
        return {
            "cache_implementation": self.llm_cache_implementation,
            "compile_config": self.llm_compile_config,
        }

    def _warm_codec_llm(self, reference_audio: np.ndarray) -> None:
        warmup_path = self.paths.output / ".codec-audio-warmup.wav"
        sf.write(
            warmup_path,
            reference_audio[: round(1.5 * 16_000)],
            16_000,
            subtype="PCM_16",
        )
        try:
            inputs, _, _ = self._render_audio_prompt(warmup_path, [])
        finally:
            warmup_path.unlink(missing_ok=True)
        inputs = {
            name: value.to(self.codec_llm_device)
            for name, value in inputs.items()
        }
        with torch.inference_mode():
            self.codec_model.generate(
                **inputs,
                max_new_tokens=2,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

    def _warm_llm_decoder(self, reference_audio: np.ndarray) -> None:
        warmup_path = self.paths.output / ".gemma-audio-warmup.wav"
        default_cache_length = (self.static_prompt_length or 0) + 2_048
        cache_length = int(
            os.environ.get(
                "DEMO_LLM_STATIC_CACHE_LENGTH",
                str(default_cache_length),
            )
        )
        started = time.perf_counter()
        prompt_lengths: list[int] = []
        try:
            for duration_seconds in (1.5,):
                sf.write(
                    warmup_path,
                    reference_audio[: round(duration_seconds * 16_000)],
                    16_000,
                    subtype="PCM_16",
                )
                inputs, prompt_tokens, _ = self._render_audio_prompt(
                    warmup_path,
                    [],
                )
                inputs = {
                    name: value.to(self.llm_device)
                    for name, value in inputs.items()
                }
                prompt_lengths.append(prompt_tokens)
                generation_start = int(inputs["input_ids"].shape[1])
                max_new_tokens = max(cache_length - generation_start, 2)
                with torch.inference_mode():
                    self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=self.tokenizer.pad_token_id,
                        stopping_criteria=StoppingCriteriaList(
                            [StopAfterGeneratedTokens(generation_start, 2)]
                        ),
                        **self._generation_cache_kwargs(),
                    )
        finally:
            warmup_path.unlink(missing_ok=True)
        self._llm_warmup_prompt_tokens = prompt_lengths
        self._llm_warmup_seconds = time.perf_counter() - started
        print(
            "[runtime] Gemma decode graph ready in "
            f"{self._llm_warmup_seconds:.2f}s "
            f"(prompts={prompt_lengths}, cache={cache_length})",
            flush=True,
        )

    def _generate_forced_codec_speech(
        self,
        inputs: dict[str, torch.Tensor],
        constraint: ForcedCodecSpeech,
        streamer: TokenQueueStreamer,
        cancel_event: threading.Event,
        model=None,
        device: torch.device | None = None,
    ) -> None:
        """Greedy decode a forced speech template without full-vocabulary logits."""
        model = model or self.model
        device = device or self.llm_device
        if not hasattr(model, "model") or not hasattr(model, "lm_head"):
            raise TypeError("Model does not expose a base model and language head")

        attention_mask = inputs.get("attention_mask")
        streamer.put(inputs["input_ids"])
        outputs = model.model(
            **inputs,
            use_cache=True,
            return_dict=True,
        )
        hidden_state = outputs.last_hidden_state[:, -1, :]
        past_key_values = outputs.past_key_values
        lm_head_weight = model.lm_head.weight

        for position, (start, end) in enumerate(constraint.steps):
            if cancel_event.is_set():
                break
            if end - start == 1:
                token_id = start
            else:
                restricted_logits = torch.nn.functional.linear(
                    hidden_state,
                    lm_head_weight[start:end],
                )
                token_id = start + int(restricted_logits.argmax(dim=-1).item())

            token = torch.tensor(
                [[token_id]],
                dtype=torch.long,
                device=device,
            )
            streamer.put(token)
            if position + 1 >= constraint.required_tokens:
                break

            if attention_mask is not None:
                attention_mask = torch.cat(
                    (
                        attention_mask,
                        attention_mask.new_ones((attention_mask.shape[0], 1)),
                    ),
                    dim=-1,
                )
            outputs = model.model(
                input_ids=token,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
                mm_token_type_ids=None,
            )
            hidden_state = outputs.last_hidden_state[:, -1, :]
            past_key_values = outputs.past_key_values
        streamer.end()

    def _system_message(self) -> dict[str, str]:
        return {
            "role": "system",
            "content": SYSTEM_PROMPT + "\n\n可用工具：\n" + model_tools_json(),
        }

    @staticmethod
    def _is_tool_result_message(message: dict[str, Any]) -> bool:
        return (
            message.get("role") == "user"
            and isinstance(message.get("content"), str)
            and message["content"].lstrip().startswith("<TOOL_RESULT>")
        )

    def _select_history(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        selected_history = list(history[-self.max_history_messages :])
        while selected_history and (
            selected_history[0].get("role") == "assistant"
            or self._is_tool_result_message(selected_history[0])
        ):
            selected_history = selected_history[1:]
        return selected_history

    @staticmethod
    def _uses_audio(messages: list[dict[str, Any]]) -> bool:
        for message in messages:
            content = message.get("content")
            if isinstance(content, list) and any(
                isinstance(item, dict) and item.get("type") == "audio"
                for item in content
            ):
                return True
        return False

    def _render_conversation_prompt(
        self,
        history: list[dict[str, Any]],
        current_messages: list[dict[str, Any]],
    ) -> tuple[dict[str, torch.Tensor], int, int]:
        selected_history = self._select_history(history)
        while True:
            conversation = [*selected_history, *current_messages]
            messages = [self._system_message(), *conversation]
            if self._uses_audio(conversation):
                inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"sampling_rate": 16_000},
                )
            else:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = self.tokenizer(
                    prompt, add_special_tokens=False, return_tensors="pt"
                )
            prompt_tokens = int(inputs["input_ids"].shape[1])
            prompt_limit = self.max_prompt_tokens
            if self.static_prompt_length is not None:
                prompt_limit = min(prompt_limit, self.static_prompt_length)
            if prompt_tokens <= prompt_limit:
                return (
                    self._pad_static_prompt(inputs),
                    prompt_tokens,
                    len(selected_history),
                )
            if not selected_history:
                raise ValueError(
                    f"Prompt has {prompt_tokens} tokens, exceeding the live "
                    f"limit of {prompt_limit}"
                )
            selected_history = self._select_history(selected_history[1:])

    def _pad_static_prompt(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if self.static_prompt_length is None:
            return inputs
        current_length = int(inputs["input_ids"].shape[-1])
        pad_length = self.static_prompt_length - current_length
        if pad_length < 0:
            raise ValueError(
                f"Cannot pad {current_length} tokens to "
                f"{self.static_prompt_length}"
            )
        if pad_length == 0:
            return inputs
        padded = dict(inputs)
        for name in ("input_ids", "attention_mask", "mm_token_type_ids"):
            value = padded.get(name)
            if value is None:
                continue
            pad_value = self.tokenizer.pad_token_id if name == "input_ids" else 0
            padded[name] = torch.nn.functional.pad(
                value,
                (pad_length, 0),
                value=pad_value,
            )
        return padded

    def _render_prompt(
        self, user_text: str, history: list[dict[str, Any]]
    ) -> tuple[dict[str, torch.Tensor], int, int]:
        return self._render_conversation_prompt(
            history, [{"role": "user", "content": user_text}]
        )

    def _render_audio_prompt(
        self, audio_path: Path, history: list[dict[str, Any]]
    ) -> tuple[dict[str, torch.Tensor], int, int]:
        return self._render_conversation_prompt(
            history,
            [
                {
                    "role": "user",
                    "content": [{"type": "audio", "path": str(audio_path)}],
                }
            ],
        )

    def generate_turn(
        self,
        user_text: str,
        history: list[dict[str, Any]],
        settings: TurnSettings,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        if not self.ready:
            raise RuntimeError("Models are not ready")
        progress = progress or (lambda _: None)
        inputs, prompt_tokens, retained_history = self._render_prompt(user_text, history)
        inputs = {name: value.to(self.llm_device) for name, value in inputs.items()}
        stop_ids = self.tokenizer.encode("<turn|>", add_special_tokens=False)
        generation_start = int(inputs["input_ids"].shape[1])

        progress(
            {
                "type": "llm.start",
                "promptTokens": prompt_tokens,
                "historyMessages": retained_history,
            }
        )
        started = time.perf_counter()
        def produce_output():
            with torch.inference_mode():
                return self.model.generate(
                    **inputs,
                    max_new_tokens=settings.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    stopping_criteria=StoppingCriteriaList(
                        [
                            StopOnTokenSequence(stop_ids),
                            StopOnDecodedText(
                                self.tokenizer,
                                "</TOOL_CALL>",
                                generation_start,
                            ),
                        ]
                    ),
                    **self._generation_cache_kwargs(),
                )

        output = self._llm_executor.submit(produce_output).result()
        generation_seconds = time.perf_counter() - started
        generated_ids = output[0, inputs["input_ids"].shape[1] :].tolist()
        raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        analysis = analyze_speech(self.tokenizer, generated_ids)
        try:
            segments = extract_speech_segments(
                self.tokenizer, raw_output, strict=False
            )
        except ValueError:
            segments = []
        protocol = self._analyze_protocol(raw_output)
        tool_calls = [call.as_openai() for call in parse_tool_calls(raw_output)]

        assistant_history = self._build_safe_assistant_history(
            raw_output, segments, analysis["closed_say"]
        )
        result = {
            "promptTokens": prompt_tokens,
            "generatedTokens": len(generated_ids),
            "generationSeconds": generation_seconds,
            "tokensPerSecond": len(generated_ids) / max(generation_seconds, 1e-6),
            "stoppedOnTurnEnd": (
                len(generated_ids) >= len(stop_ids)
                and generated_ids[-len(stop_ids) :] == stop_ids
            ),
            "stoppedOnToolCall": raw_output.rstrip().endswith("</TOOL_CALL>"),
            "closedSay": analysis["closed_say"],
            "speechText": analysis["speech_text"].strip(),
            "validFrames": analysis["valid_frames"],
            "invalidFrames": analysis["invalid_frames"],
            "speechSegments": [
                {
                    "index": index,
                    "text": segment.text.strip(),
                    "frames": len(segment.text_ids),
                }
                for index, segment in enumerate(segments, start=1)
            ],
            "protocol": protocol,
            "toolCalls": tool_calls,
            "rawOutput": raw_output,
            "assistantHistory": assistant_history,
            "segmentsForDecode": segments,
        }
        progress(
            {
                "type": "llm.result",
                **{
                    key: value
                    for key, value in result.items()
                    if key not in {"assistantHistory", "segmentsForDecode"}
                },
            }
        )
        return result

    def _generate_live_phase(
        self,
        history: list[dict[str, Any]],
        current_messages: list[dict[str, Any]],
        settings: TurnSettings,
        cancel_event: threading.Event,
        progress: Callable[[dict], None],
        request_id: str,
        phase_index: int,
        chunk_sequence_start: int,
        overall_started: float,
        speech_executor: ThreadPoolExecutor,
        forced_say_segments: list[str] | None = None,
    ) -> dict:
        inputs, prompt_tokens, retained_history = self._render_conversation_prompt(
            history, current_messages
        )
        stop_ids = self.tokenizer.encode("<turn|>", add_special_tokens=False)
        generation_start = int(inputs["input_ids"].shape[1])
        speech_constraint = (
            ForcedCodecSpeech(
                self.tokenizer,
                forced_say_segments,
                generation_start,
            )
            if forced_say_segments
            else None
        )
        use_codec_sidecar = (
            self.codec_model is not None
            and (speech_constraint is not None or settings.fast_live)
        )
        generation_model = self.codec_model if use_codec_sidecar else self.model
        generation_device = (
            self.codec_llm_device if use_codec_sidecar else self.llm_device
        )
        generation_executor = (
            self._codec_executor if use_codec_sidecar else self._llm_executor
        )
        generation_model_name = (
            self.codec_llm_path.name if use_codec_sidecar else self.paths.llm.name
        )
        generation_cache_kwargs = (
            {} if use_codec_sidecar else self._generation_cache_kwargs()
        )
        inputs = {
            name: value.to(generation_device) for name, value in inputs.items()
        }
        generation_limit = (
            speech_constraint.required_tokens
            if speech_constraint is not None
            else settings.max_new_tokens
        )
        streamer = TokenQueueStreamer()
        chunker = StreamingSayChunker(self.tokenizer)
        generation_errors: list[BaseException] = []
        generation_elapsed: list[float] = []
        generated_ids: list[int] = []
        speech_jobs: list[Future[dict | None]] = []
        started = time.perf_counter()
        use_restricted_projection = (
            speech_constraint is not None
            and (
                (
                    use_codec_sidecar
                    and self.codec_restricted_projection
                )
                or (
                    not use_codec_sidecar
                    and self.restricted_codec_projection
                )
            )
        )

        progress(
            {
                "type": "llm.start",
                "requestId": request_id,
                "phase": phase_index,
                "promptTokens": prompt_tokens,
                "historyMessages": retained_history,
                "inputMode": "audio" if phase_index == 0 else "tool_result",
                "constrainedSpeech": speech_constraint is not None,
                "restrictedCodecProjection": use_restricted_projection,
                "generationModel": generation_model_name,
                "codecSidecar": use_codec_sidecar,
                "fastLive": settings.fast_live,
            }
        )

        def produce_tokens() -> None:
            generation_started = time.perf_counter()
            try:
                with torch.inference_mode():
                    if use_restricted_projection:
                        self._generate_forced_codec_speech(
                            inputs,
                            speech_constraint,
                            streamer,
                            cancel_event,
                            model=generation_model,
                            device=generation_device,
                        )
                    else:
                        generation_model.generate(
                            **inputs,
                            max_new_tokens=generation_limit,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=self.tokenizer.pad_token_id,
                            logits_processor=(
                                LogitsProcessorList([speech_constraint])
                                if speech_constraint is not None
                                else None
                            ),
                            stopping_criteria=StoppingCriteriaList(
                                [
                                    StopOnTokenSequence(stop_ids),
                                    StopOnDecodedText(
                                        self.tokenizer,
                                        "</TOOL_CALL>",
                                        generation_start,
                                    ),
                                    StopOnEvent(cancel_event),
                                ]
                            ),
                            streamer=streamer,
                            **generation_cache_kwargs,
                        )
            except BaseException as exc:
                generation_errors.append(exc)
                streamer.end()
            finally:
                generation_elapsed.append(time.perf_counter() - generation_started)

        producer = generation_executor.submit(produce_tokens)

        live_decode_ratio = min(settings.max_unit_text_ratio, 10.0)
        decode_args = SimpleNamespace(
            top_k=settings.top_k,
            top_p=settings.top_p,
            temperature=settings.temperature,
            repetition_penalty=1.0,
            max_unit_text_ratio=live_decode_ratio,
        )

        def decode_live_chunk(
            segment: SpeechSegment,
            chunk_index: int,
            queued_at: float,
        ) -> dict | None:
            if cancel_event.is_set():
                return None
            decode_started = time.perf_counter()
            waveform, current_rate, units = decode_segment(
                segment,
                self.quantizer,
                self.decoder,
                self.speaker_embedding,
                self.taste_device,
                decode_args,
            )
            effective_ratio = decode_args.max_unit_text_ratio
            unit_limit = int(len(segment.text_ids) * effective_ratio)
            unit_text_ratio = units / max(len(segment.text_ids), 1)
            if cancel_event.is_set():
                return None
            waveform = apply_edge_fade(waveform, current_rate)
            path = self.paths.output / f"{request_id}-live{chunk_index}.wav"
            sf.write(path, waveform, current_rate, subtype="PCM_16")
            pcm16 = np.clip(
                waveform * 32768.0, -32768, 32767
            ).astype("<i2", copy=False).tobytes()
            decode_finished = time.perf_counter()
            elapsed = decode_finished - decode_started
            duration = len(waveform) / current_rate
            item = {
                "index": chunk_index,
                "sequence": chunk_index,
                "text": segment.text,
                "frames": len(segment.text_ids),
                "units": units,
                "unitTextRatio": unit_text_ratio,
                "unitLimit": unit_limit,
                "singlePassDecode": True,
                "sampleRate": current_rate,
                "durationSeconds": duration,
                "decodeSeconds": elapsed,
                "decodeQueueSeconds": decode_started - queued_at,
                "pauseMs": min(settings.silence_ms, 120),
                "audioUrl": f"/generated/{path.name}",
                "audioTransport": "pcm_s16le_ws_v1",
                "pcmBytes": len(pcm16),
                "pcmSamples": len(pcm16) // 2,
                "pcmPacketMs": PCM_PACKET_MILLISECONDS,
                "pcmPacketCount": pcm_packet_count(
                    len(pcm16) // 2, current_rate
                ),
            }
            progress(
                {
                    "type": "audio.chunk",
                    "requestId": request_id,
                    "phase": phase_index,
                    **item,
                    "latencySeconds": time.perf_counter() - overall_started,
                    "_pcm16": pcm16,
                }
            )
            return {
                "chunk": item,
                "waveform": waveform,
                "sampleRate": current_rate,
                "firstAudioSeconds": decode_finished - overall_started,
                "decodeStartedAt": decode_started,
                "decodeFinishedAt": decode_finished,
            }

        def submit_live_chunk(segment: SpeechSegment) -> None:
            if cancel_event.is_set():
                return
            chunk_index = chunk_sequence_start + len(speech_jobs) + 1
            progress(
                {
                    "type": "response.text.delta",
                    "requestId": request_id,
                    "phase": phase_index,
                    "sequence": chunk_index,
                    "text": segment.text,
                    "frames": len(segment.text_ids),
                }
            )
            speech_jobs.append(
                speech_executor.submit(
                    decode_live_chunk,
                    segment,
                    chunk_index,
                    time.perf_counter(),
                )
            )

        try:
            for token_id in streamer:
                generated_ids.append(token_id)
                for segment in chunker.feed(token_id):
                    submit_live_chunk(segment)
            if not cancel_event.is_set():
                for segment in chunker.finish():
                    submit_live_chunk(segment)
        finally:
            producer.result()

        if generation_errors:
            raise generation_errors[0]

        raw_output = self.tokenizer.decode(
            generated_ids, skip_special_tokens=False
        )
        analysis = analyze_speech(self.tokenizer, generated_ids)
        try:
            segments = extract_speech_segments(
                self.tokenizer, raw_output, strict=False
            )
        except ValueError:
            segments = []
        assistant_history = self._build_safe_assistant_history(
            raw_output, segments, analysis["closed_say"]
        )

        generation_seconds = generation_elapsed[0] if generation_elapsed else 0.0
        tool_calls = parse_tool_calls(raw_output)
        result = {
            "requestId": request_id,
            "phase": phase_index,
            "cancelled": cancel_event.is_set(),
            "promptTokens": prompt_tokens,
            "generatedTokens": len(generated_ids),
            "generationSeconds": generation_seconds,
            "constrainedSpeech": speech_constraint is not None,
            "restrictedCodecProjection": use_restricted_projection,
            "generationModel": generation_model_name,
            "codecSidecar": use_codec_sidecar,
            "fastLive": settings.fast_live,
            "phaseSeconds": time.perf_counter() - started,
            "firstAudioSeconds": None,
            "tokensPerSecond": len(generated_ids) / max(generation_seconds, 1e-6),
            "stoppedOnTurnEnd": (
                len(generated_ids) >= len(stop_ids)
                and generated_ids[-len(stop_ids) :] == stop_ids
            ),
            "stoppedOnToolCall": raw_output.rstrip().endswith("</TOOL_CALL>"),
            "closedSay": analysis["closed_say"],
            "speechText": analysis["speech_text"].strip(),
            "validFrames": analysis["valid_frames"],
            "invalidFrames": analysis["invalid_frames"] + chunker.invalid_frames,
            "rawOutput": raw_output,
            "assistantHistory": assistant_history,
            "historyUsable": bool(assistant_history.strip()),
            "protocol": self._analyze_protocol(raw_output),
            "toolCalls": [call.as_openai() for call in tool_calls],
            "parsedToolCalls": tool_calls,
            "sampleRate": None,
            "audioChunks": [],
            "waveformsForCombine": [],
            "speechJobs": speech_jobs,
            "scheduledAudioChunks": len(speech_jobs),
        }
        progress(
            {
                "type": "llm.result",
                **{
                    key: value
                    for key, value in result.items()
                    if key
                    not in {
                        "assistantHistory",
                        "audioChunks",
                        "parsedToolCalls",
                        "speechJobs",
                        "waveformsForCombine",
                    }
                },
            }
        )
        return result

    def generate_live_turn(
        self,
        audio_path: Path,
        history: list[dict[str, Any]],
        settings: TurnSettings,
        cancel_event: threading.Event,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        """Run one native-audio agent turn, including bounded tool execution."""
        if not self.ready:
            raise RuntimeError("Models are not ready")
        progress = progress or (lambda _: None)
        audio_path = Path(audio_path).expanduser().resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio prompt not found: {audio_path}")

        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        current_messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [{"type": "audio", "path": str(audio_path)}],
            }
        ]
        history_messages = list(current_messages)
        pending_phases: list[dict[str, Any]] = []
        all_raw_output: list[str] = []
        all_speech_text: list[str] = []
        all_chunks: list[dict[str, Any]] = []
        all_waveforms: list[np.ndarray] = []
        all_tool_calls: list[dict[str, Any]] = []
        all_tool_results: list[dict[str, Any]] = []
        sample_rate: int | None = None
        first_audio_seconds: float | None = None
        tool_intervals: list[tuple[float, float]] = []
        stop_reason = "complete"

        if self.taste_device.type == "cuda":
            taste_index = self.taste_device.index or 0
            torch.cuda.default_generators[taste_index].manual_seed(settings.seed)
        progress(
            {
                "type": "response.start",
                "requestId": request_id,
                "inputMode": "audio",
            }
        )

        scheduled_chunks = 0
        speech_executor = self._taste_executor
        try:
            next_forced_say_segments: list[str] | None = None
            for phase_index in range(self.max_tool_rounds + 1):
                phase_forced_say_segments = next_forced_say_segments
                next_forced_say_segments = None
                phase = self._generate_live_phase(
                    history=history,
                    current_messages=current_messages,
                    settings=settings,
                    cancel_event=cancel_event,
                    progress=progress,
                    request_id=request_id,
                    phase_index=phase_index,
                    chunk_sequence_start=scheduled_chunks,
                    overall_started=started,
                    speech_executor=speech_executor,
                    forced_say_segments=phase_forced_say_segments,
                )
                pending_phases.append(phase)
                scheduled_chunks += phase["scheduledAudioChunks"]
                all_raw_output.append(phase["rawOutput"])
                if phase["speechText"]:
                    all_speech_text.append(phase["speechText"])

                assistant_history = phase["assistantHistory"]
                if assistant_history.strip():
                    assistant_message = {
                        "role": "assistant",
                        "content": assistant_history,
                    }
                    current_messages.append(assistant_message)
                    history_messages.append(assistant_message)

                calls = phase["parsedToolCalls"]
                if cancel_event.is_set():
                    stop_reason = "cancelled"
                    break
                if not calls:
                    if (
                        phase["generatedTokens"] >= settings.max_new_tokens
                        and not phase["stoppedOnTurnEnd"]
                    ):
                        stop_reason = "max_tokens"
                    break
                if phase_index >= self.max_tool_rounds:
                    stop_reason = "tool_limit"
                    progress(
                        {
                            "type": "tool.loop.limit",
                            "requestId": request_id,
                            "maxToolRounds": self.max_tool_rounds,
                        }
                    )
                    break

                result_messages: list[str] = []
                result_spoken_segments: list[str] = []
                openai_calls = [call.as_openai() for call in calls]
                all_tool_calls.extend(openai_calls)
                for call, openai_call in zip(calls, openai_calls, strict=True):
                    parallel_audio_decode = any(
                        not job.done()
                        for pending_phase in pending_phases
                        for job in pending_phase["speechJobs"]
                    )
                    progress(
                        {
                            "type": "tool.call",
                            "requestId": request_id,
                            "phase": phase_index,
                            "toolCall": openai_call,
                            "toolCalls": openai_calls,
                            "parallelAudioDecode": parallel_audio_decode,
                        }
                    )
                    tool_started = time.perf_counter()
                    tool_result = execute_tool_call(call)
                    tool_finished = time.perf_counter()
                    tool_intervals.append((tool_started, tool_finished))
                    result_messages.append(tool_result.stitch_message())
                    if tool_result.ok and isinstance(tool_result.response, dict):
                        result_spoken_segments.extend(
                            segment.strip()
                            for segment in (
                                tool_result.response.get("spoken_segments") or []
                            )
                            if isinstance(segment, str) and segment.strip()
                        )
                    openai_result = tool_result.as_openai_message()
                    all_tool_results.append(openai_result)
                    progress(
                        {
                            "type": "tool.result",
                            "requestId": request_id,
                            "phase": phase_index,
                            "toolCallId": call.id,
                            "name": call.name,
                            "ok": tool_result.ok,
                            "durationSeconds": tool_finished - tool_started,
                            "parallelAudioDecode": parallel_audio_decode,
                            "output": openai_result,
                            "result": tool_result.payload(),
                        }
                    )
                    if cancel_event.is_set():
                        stop_reason = "cancelled"
                        break
                if result_messages:
                    result_message = {
                        "role": "user",
                        "content": "\n".join(result_messages),
                    }
                    current_messages.append(result_message)
                    history_messages.append(result_message)
                if result_spoken_segments:
                    next_forced_say_segments = result_spoken_segments
                if cancel_event.is_set():
                    break
        finally:
            if cancel_event.is_set():
                for phase in pending_phases:
                    for job in phase["speechJobs"]:
                        job.cancel()

        speech_intervals: list[tuple[float, float]] = []
        phase_results: list[dict[str, Any]] = []
        for phase in pending_phases:
            decoded_chunks: list[dict[str, Any]] = []
            phase_waveforms: list[np.ndarray] = []
            phase_first_audio: float | None = None
            for job in phase["speechJobs"]:
                if job.cancelled():
                    continue
                decoded = job.result()
                if decoded is None:
                    continue
                current_rate = decoded["sampleRate"]
                if sample_rate is not None and sample_rate != current_rate:
                    raise RuntimeError("Taste changed sample rate between tool phases")
                sample_rate = current_rate
                decoded_chunks.append(decoded["chunk"])
                phase_waveforms.append(decoded["waveform"])
                speech_intervals.append(
                    (decoded["decodeStartedAt"], decoded["decodeFinishedAt"])
                )
                audio_seconds = decoded["firstAudioSeconds"]
                if phase_first_audio is None or audio_seconds < phase_first_audio:
                    phase_first_audio = audio_seconds
                if first_audio_seconds is None or audio_seconds < first_audio_seconds:
                    first_audio_seconds = audio_seconds

            phase["firstAudioSeconds"] = phase_first_audio
            phase["sampleRate"] = (
                decoded_chunks[0]["sampleRate"] if decoded_chunks else None
            )
            phase["audioChunks"] = decoded_chunks
            phase["waveformsForCombine"] = phase_waveforms
            phase["audioDecodeSeconds"] = sum(
                chunk["decodeSeconds"] for chunk in decoded_chunks
            )
            all_chunks.extend(decoded_chunks)
            all_waveforms.extend(phase_waveforms)
            phase_results.append(
                {
                    key: value
                    for key, value in phase.items()
                    if key
                    not in {
                        "assistantHistory",
                        "audioChunks",
                        "parsedToolCalls",
                        "speechJobs",
                        "waveformsForCombine",
                    }
                }
            )

        tool_audio_overlap_seconds = sum(
            max(0.0, min(tool_end, audio_end) - max(tool_start, audio_start))
            for tool_start, tool_end in tool_intervals
            for audio_start, audio_end in speech_intervals
        )

        combined_url = None
        duration_seconds = 0.0
        if all_waveforms and sample_rate is not None:
            gap = np.zeros(
                round(sample_rate * min(settings.silence_ms, 120) / 1000),
                dtype=np.float32,
            )
            combined_parts: list[np.ndarray] = []
            for index, waveform in enumerate(all_waveforms):
                if index and gap.size:
                    combined_parts.append(gap)
                combined_parts.append(waveform)
            combined = np.concatenate(combined_parts)
            combined_path = self.paths.output / f"{request_id}-live-combined.wav"
            sf.write(combined_path, combined, sample_rate, subtype="PCM_16")
            combined_url = f"/generated/{combined_path.name}"
            duration_seconds = len(combined) / sample_rate

        generated_tokens = sum(phase["generatedTokens"] for phase in phase_results)
        generation_seconds = sum(
            phase["generationSeconds"] for phase in phase_results
        )
        valid_frames = sum(phase["validFrames"] for phase in phase_results)
        invalid_frames = sum(phase["invalidFrames"] for phase in phase_results)
        prompt_tokens = sum(phase["promptTokens"] for phase in phase_results)
        result = {
            "requestId": request_id,
            "cancelled": cancel_event.is_set(),
            "stopReason": stop_reason,
            "promptTokens": prompt_tokens,
            "generatedTokens": generated_tokens,
            "generationSeconds": generation_seconds,
            "totalSeconds": time.perf_counter() - started,
            "firstAudioSeconds": first_audio_seconds,
            "tokensPerSecond": generated_tokens / max(generation_seconds, 1e-6),
            "closedSay": all(phase["closedSay"] for phase in phase_results),
            "speechText": " ".join(all_speech_text).strip(),
            "validFrames": valid_frames,
            "invalidFrames": invalid_frames,
            "rawOutput": "\n".join(all_raw_output),
            "assistantHistory": next(
                (
                    message["content"]
                    for message in reversed(history_messages)
                    if message["role"] == "assistant"
                ),
                "",
            ),
            "historyMessages": history_messages,
            "historyUsable": any(
                message["role"] == "assistant" for message in history_messages
            ),
            "toolCalls": all_tool_calls,
            "toolResults": all_tool_results,
            "toolRounds": len(all_tool_results),
            "toolAudioOverlapSeconds": tool_audio_overlap_seconds,
            "parallelToolAudio": tool_audio_overlap_seconds > 0,
            "phases": phase_results,
            "audioUrl": combined_url,
            "sampleRate": sample_rate,
            "audioDurationSeconds": duration_seconds,
            "audioChunks": all_chunks,
        }
        progress(
            {
                "type": "response.complete",
                **{
                    key: value
                    for key, value in result.items()
                    if key
                    not in {
                        "assistantHistory",
                        "historyMessages",
                        "rawOutput",
                        "phases",
                    }
                },
            }
        )
        self._prune_outputs()
        return result

    def _build_safe_assistant_history(
        self,
        raw_output: str,
        segments: list[SpeechSegment],
        closed_say: bool,
    ) -> str:
        assistant_history = raw_output
        if assistant_history.endswith("<turn|>"):
            assistant_history = assistant_history[: -len("<turn|>")]
        if closed_say:
            return assistant_history

        last_open = assistant_history.rfind("<SAY>")
        last_close = assistant_history.rfind("</SAY>")
        if last_open <= last_close or not segments:
            return assistant_history

        segment = segments[-1]
        interleaved = []
        for text_id, indices in zip(
            segment.text_ids, segment.taste_indices, strict=True
        ):
            interleaved.append(
                self.tokenizer.decode([text_id], skip_special_tokens=False)
            )
            interleaved.extend(
                f"<{chr(ord('a') + codebook)}_{index}>"
                for codebook, index in enumerate(indices)
            )
        return (
            assistant_history[:last_open]
            + "<SAY>"
            + "".join(interleaved)
            + "</SAY>"
        )

    def decode_turn(
        self,
        segments: list[SpeechSegment],
        settings: TurnSettings,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        if not self.ready:
            raise RuntimeError("Models are not ready")
        progress = progress or (lambda _: None)
        request_id = uuid.uuid4().hex[:12]
        torch.manual_seed(settings.seed)
        torch.cuda.manual_seed_all(settings.seed)
        decode_args = SimpleNamespace(
            top_k=settings.top_k,
            top_p=settings.top_p,
            temperature=settings.temperature,
            max_unit_text_ratio=settings.max_unit_text_ratio,
        )
        progress({"type": "tts.start", "segmentCount": len(segments)})
        started = time.perf_counter()
        waveforms: list[np.ndarray] = []
        sample_rate: int | None = None
        segment_results = []

        for index, segment in enumerate(segments, start=1):
            segment_started = time.perf_counter()
            waveform, current_rate, units = decode_segment(
                segment,
                self.quantizer,
                self.decoder,
                self.speaker_embedding,
                self.taste_device,
                decode_args,
            )
            if sample_rate is not None and sample_rate != current_rate:
                raise RuntimeError("Taste changed sample rate between SAY segments")
            sample_rate = current_rate
            waveform = apply_edge_fade(waveform, sample_rate)
            path = self.paths.output / f"{request_id}-say{index}.wav"
            sf.write(path, waveform, sample_rate, subtype="PCM_16")
            duration = len(waveform) / sample_rate
            item = {
                "index": index,
                "text": segment.text.strip(),
                "frames": len(segment.text_ids),
                "units": units,
                "durationSeconds": duration,
                "decodeSeconds": time.perf_counter() - segment_started,
                "audioUrl": f"/generated/{path.name}",
            }
            segment_results.append(item)
            waveforms.append(waveform)
            progress({"type": "tts.segment", **item})

        if sample_rate is None:
            raise RuntimeError("No audio segments were decoded")
        silence = np.zeros(
            round(sample_rate * settings.silence_ms / 1000), dtype=np.float32
        )
        combined_parts = []
        for index, waveform in enumerate(waveforms):
            if index:
                combined_parts.append(silence)
            combined_parts.append(waveform)
        combined = np.concatenate(combined_parts)
        combined_path = self.paths.output / f"{request_id}-combined.wav"
        sf.write(combined_path, combined, sample_rate, subtype="PCM_16")
        decode_seconds = time.perf_counter() - started
        result = {
            "requestId": request_id,
            "audioUrl": f"/generated/{combined_path.name}",
            "sampleRate": sample_rate,
            "durationSeconds": len(combined) / sample_rate,
            "decodeSeconds": decode_seconds,
            "segments": segment_results,
            "settings": asdict(settings),
        }
        self._prune_outputs()
        progress({"type": "tts.result", **result})
        return result

    def _analyze_protocol(self, raw_output: str) -> dict:
        parsed_calls = parse_tool_calls(raw_output)
        return {
            "sayCount": raw_output.count("<SAY>"),
            "soprCount": len(SOPR_RE.findall(raw_output)),
            "toolCallCount": raw_output.count("<TOOL_CALL>"),
            "toolCalls": [
                {
                    "parsed": True,
                    "value": call.raw,
                    "openai": call.as_openai(),
                }
                for call in parsed_calls
            ],
            "generatedToolResult": "<TOOL_RESULT>" in raw_output,
        }

    def _prune_outputs(self, keep: int = 80) -> None:
        files = sorted(
            self.paths.output.glob("*.wav"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in files[keep:]:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def release(self) -> None:
        self._llm_executor.shutdown(wait=True, cancel_futures=True)
        self._taste_executor.shutdown(wait=True, cancel_futures=True)
        self._codec_executor.shutdown(wait=True, cancel_futures=True)
        self.model = None
        self.codec_model = None
        self.decoder = None
        self.quantizer = None
        self.processor = None
        self.tokenizer = None
        self.speaker_embedding = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
