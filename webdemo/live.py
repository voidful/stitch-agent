from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from webdemo.pcm_protocol import check_input_format, input_samples


@dataclass
class VadConfig:
    sample_rate: int = 16_000
    threshold: float = 0.025
    speech_start_ms: int = 180
    silence_ms: int = 700
    pre_roll_ms: int = 240
    min_utterance_ms: int = 360
    max_utterance_ms: int = 30_000

    @classmethod
    def from_payload(cls, payload: dict | None) -> "VadConfig":
        if payload is not None and not isinstance(payload, dict):
            raise ValueError("audio must be a JSON object")
        payload = payload or {}
        check_input_format(
            payload.get("sampleRate", 16_000),
            payload.get("channels", 1),
            payload.get("format", "s16le"),
        )
        return cls(
            sample_rate=16_000,
            threshold=min(max(float(payload.get("vadThreshold", 0.025)), 0.008), 0.1),
            speech_start_ms=min(
                max(int(payload.get("speechStartMs", 180)), 100), 600
            ),
            silence_ms=min(max(int(payload.get("silenceMs", 700)), 300), 2_000),
            pre_roll_ms=min(max(int(payload.get("preRollMs", 240)), 80), 800),
            min_utterance_ms=min(
                max(int(payload.get("minUtteranceMs", 360)), 200), 2_000
            ),
            max_utterance_ms=min(
                max(int(payload.get("maxUtteranceMs", 30_000)), 3_000), 60_000
            ),
        )


class EnergyVad:
    """Low-latency adaptive energy VAD for 16-bit mono PCM chunks."""

    def __init__(self, config: VadConfig) -> None:
        self.config = config
        self.noise_floor = 0.003
        self.in_speech = False
        self._pre_roll: deque[tuple[bytes, int]] = deque()
        self._pre_roll_samples = 0
        self._speech = bytearray()
        self._speech_samples = 0
        self._voiced_samples = 0
        self._start_samples = 0
        self._silence_samples = 0
        self._speech_announced = False
        self._utterance_index = 0

    @property
    def threshold(self) -> float:
        adaptive = max(self.config.threshold, self.noise_floor * 2.8)
        return min(adaptive, self.config.threshold * 2.25)

    @property
    def release_threshold(self) -> float:
        return max(self.config.threshold * 0.55, self.threshold * 0.7)

    def feed(self, chunk: bytes) -> tuple[list[dict], bytes | None]:
        input_samples(chunk)  # Reject the entire frame before changing VAD state.
        pcm = np.frombuffer(chunk, dtype="<i2")
        samples = pcm.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples, dtype=np.float64)))
        events: list[dict] = []

        if not self.in_speech:
            active = rms >= self.threshold
            if not active:
                self.noise_floor = 0.98 * self.noise_floor + 0.02 * min(
                    rms, self.threshold * 0.9
                )
            self._append_pre_roll(chunk, pcm.size)
            if active:
                self._start_samples += pcm.size
            else:
                self._start_samples = 0

            required = self._samples(self.config.speech_start_ms)
            if self._start_samples >= required:
                self.in_speech = True
                self._speech = bytearray(
                    b"".join(part for part, _ in self._pre_roll)
                )
                self._speech_samples = self._pre_roll_samples
                self._voiced_samples = self._start_samples
                self._silence_samples = 0
                self._pre_roll.clear()
                self._pre_roll_samples = 0
                if self._voiced_samples >= self._samples(
                    self.config.min_utterance_ms
                ):
                    self._speech_announced = True
                    events.append(self._start_event(rms))
            return events, None

        active = rms >= self.release_threshold
        self._speech.extend(chunk)
        self._speech_samples += pcm.size
        if active:
            self._voiced_samples += pcm.size
            self._silence_samples = 0
            if (
                not self._speech_announced
                and self._voiced_samples
                >= self._samples(self.config.min_utterance_ms)
            ):
                self._speech_announced = True
                events.append(self._start_event(rms))
        else:
            self._silence_samples += pcm.size

        reached_silence = self._silence_samples >= self._samples(
            self.config.silence_ms
        )
        reached_limit = self._speech_samples >= self._samples(
            self.config.max_utterance_ms
        )
        if not reached_silence and not reached_limit:
            return events, None

        utterance = self._finish_utterance()
        if utterance is None:
            return events, None
        events.append(self._end_event(len(utterance), reached_limit))
        return events, utterance

    def flush(self) -> tuple[dict | None, bytes | None]:
        if not self.in_speech:
            self.reset()
            return None, None
        utterance = self._finish_utterance()
        if utterance is None:
            return None, None
        return self._end_event(len(utterance), False), utterance

    def reset(self) -> None:
        self.in_speech = False
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._speech.clear()
        self._speech_samples = 0
        self._voiced_samples = 0
        self._start_samples = 0
        self._silence_samples = 0
        self._speech_announced = False

    def _append_pre_roll(self, chunk: bytes, sample_count: int) -> None:
        self._pre_roll.append((bytes(chunk), sample_count))
        self._pre_roll_samples += sample_count
        limit = self._samples(self.config.pre_roll_ms)
        while self._pre_roll and self._pre_roll_samples > limit:
            _, removed = self._pre_roll.popleft()
            self._pre_roll_samples -= removed

    def _finish_utterance(self) -> bytes | None:
        minimum = self._samples(self.config.min_utterance_ms)
        utterance = bytes(self._speech) if self._voiced_samples >= minimum else None
        self.reset()
        if utterance is not None:
            self._utterance_index += 1
        return utterance

    def _end_event(self, byte_count: int, limited: bool) -> dict:
        samples = byte_count // 2
        return {
            "type": "vad.speech.end",
            "utterance": self._utterance_index,
            "durationSeconds": round(samples / self.config.sample_rate, 3),
            "maxDurationReached": limited,
        }

    def _start_event(self, rms: float) -> dict:
        return {
            "type": "vad.speech.start",
            "rms": round(rms, 5),
            "threshold": round(self.threshold, 5),
            "noiseFloor": round(self.noise_floor, 5),
        }

    def _samples(self, milliseconds: int) -> int:
        return round(self.config.sample_rate * milliseconds / 1000)
