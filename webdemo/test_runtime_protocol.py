from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from decode_taste_codec_audio import BASE_VOCAB_SIZE, CODEBOOK_SIZE, NUM_CODEBOOKS
from taste_s.models.submodules.unit_decoder import CosyVoice2UnitDecoderForTasteS
from webdemo.runtime import (
    DemoRuntime,
    ForcedCodecSpeech,
    RuntimePaths,
    StopAfterGeneratedTokens,
    StopOnDecodedText,
    StreamingSayChunker,
    TokenQueueStreamer,
    TurnSettings,
    apply_edge_fade,
)
from webdemo.tools import ToolCall, ToolResult


class CharacterTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False) -> list[int]:
        if text == "<SAY>":
            return [1]
        if text == "</SAY>":
            return [2]
        if text == "<turn|>":
            return [3]
        return [ord(char) for char in text]

    def decode(self, token_ids, skip_special_tokens=False) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


class RuntimeProtocolTests(unittest.TestCase):
    @staticmethod
    def codec_frame(char: str) -> list[int]:
        return [ord(char)] + [
            BASE_VOCAB_SIZE + codebook * CODEBOOK_SIZE
            for codebook in range(NUM_CODEBOOKS)
        ]

    def feed_text(
        self,
        chunker: StreamingSayChunker,
        text: str,
    ) -> list:
        output = []
        for char in text:
            for token_id in self.codec_frame(char):
                output.extend(chunker.feed(token_id))
        return output

    def test_decoded_stop_ignores_prompt_markup(self) -> None:
        prompt = [ord(char) for char in "old </TOOL_CALL> prompt"]
        criterion = StopOnDecodedText(
            CharacterTokenizer(), "</TOOL_CALL>", len(prompt)
        )
        input_ids = torch.tensor([prompt + [ord("x")]])
        self.assertFalse(criterion(input_ids, None))

    def test_decoded_stop_handles_context_dependent_tokens(self) -> None:
        prompt = [1, 2, 3]
        generated = [ord(char) for char in '..."}}</TOOL_CALL>']
        criterion = StopOnDecodedText(
            CharacterTokenizer(), "</TOOL_CALL>", len(prompt)
        )
        input_ids = torch.tensor([prompt + generated])
        self.assertTrue(criterion(input_ids, None))

    def test_warmup_stop_uses_generated_length(self) -> None:
        criterion = StopAfterGeneratedTokens(generation_start=5, token_count=2)
        self.assertFalse(criterion(torch.zeros((1, 6), dtype=torch.long), None))
        self.assertTrue(criterion(torch.zeros((1, 7), dtype=torch.long), None))

    def test_static_prompt_padding_keeps_multimodal_fields_aligned(self) -> None:
        runtime = DemoRuntime()
        runtime.tokenizer = CharacterTokenizer()
        runtime.static_prompt_length = 5
        padded = runtime._pad_static_prompt(
            {
                "input_ids": torch.tensor([[7, 8, 9]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
                "mm_token_type_ids": torch.tensor([[0, 3, 0]]),
                "input_features": torch.ones((1, 20, 128)),
            }
        )
        self.assertEqual(padded["input_ids"].tolist(), [[0, 0, 7, 8, 9]])
        self.assertEqual(padded["attention_mask"].tolist(), [[0, 0, 1, 1, 1]])
        self.assertEqual(
            padded["mm_token_type_ids"].tolist(),
            [[0, 0, 0, 3, 0]],
        )
        self.assertEqual(tuple(padded["input_features"].shape), (1, 20, 128))

    def test_codec_generation_default_has_room_for_final_speech(self) -> None:
        settings = TurnSettings.from_payload(None)
        self.assertEqual(settings.max_new_tokens, 2048)
        self.assertFalse(settings.fast_live)
        self.assertTrue(TurnSettings.from_payload({"fastLive": True}).fast_live)
        self.assertEqual(
            TurnSettings.from_payload({"maxNewTokens": 99999}).max_new_tokens,
            4096,
        )

    def test_forced_tool_speech_keeps_text_and_codec_slot_ranges(self) -> None:
        processor = ForcedCodecSpeech(
            CharacterTokenizer(),
            ["甲"],
            generation_start=5,
        )
        self.assertEqual(processor.required_tokens, 20)
        self.assertEqual(processor.steps[0], (1, 2))
        self.assertEqual(processor.steps[1], (ord("甲"), ord("甲") + 1))
        self.assertEqual(
            processor.steps[2],
            (BASE_VOCAB_SIZE, BASE_VOCAB_SIZE + CODEBOOK_SIZE),
        )
        self.assertEqual(processor.steps[-2:], [(2, 3), (3, 4)])

        vocab_size = BASE_VOCAB_SIZE + NUM_CODEBOOKS * CODEBOOK_SIZE
        scores = torch.zeros((1, vocab_size))
        constrained = processor(torch.zeros((1, 7), dtype=torch.long), scores)
        allowed = torch.isfinite(constrained[0]).nonzero().flatten()
        self.assertEqual(allowed.numel(), CODEBOOK_SIZE)
        self.assertEqual(int(allowed[0]), BASE_VOCAB_SIZE)
        self.assertEqual(
            int(allowed[-1]),
            BASE_VOCAB_SIZE + CODEBOOK_SIZE - 1,
        )

    def test_restricted_projection_matches_each_forced_codec_range(self) -> None:
        constraint = ForcedCodecSpeech(
            CharacterTokenizer(),
            ["甲"],
            generation_start=2,
        )
        vocab_size = BASE_VOCAB_SIZE + NUM_CODEBOOKS * CODEBOOK_SIZE
        weight = torch.arange(vocab_size, dtype=torch.float32).unsqueeze(1)

        class FakeBaseModel:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, input_ids, **kwargs):
                self.calls += 1
                return SimpleNamespace(
                    last_hidden_state=torch.ones(
                        (1, input_ids.shape[1], 1), dtype=torch.float32
                    ),
                    past_key_values=object(),
                )

        runtime = DemoRuntime()
        runtime.llm_device = torch.device("cpu")
        base_model = FakeBaseModel()
        runtime.model = SimpleNamespace(
            model=base_model,
            lm_head=SimpleNamespace(weight=weight),
        )
        streamer = TokenQueueStreamer()
        runtime._generate_forced_codec_speech(
            {
                "input_ids": torch.tensor([[10, 11]], dtype=torch.long),
                "attention_mask": torch.ones((1, 2), dtype=torch.long),
            },
            constraint,
            streamer,
            threading.Event(),
        )

        generated = list(streamer)
        self.assertEqual(len(generated), constraint.required_tokens)
        self.assertEqual(generated[0:2], [1, ord("甲")])
        for codebook in range(NUM_CODEBOOKS):
            self.assertEqual(
                generated[2 + codebook],
                BASE_VOCAB_SIZE + (codebook + 1) * CODEBOOK_SIZE - 1,
            )
        self.assertEqual(generated[-2:], [2, 3])
        self.assertEqual(base_model.calls, constraint.required_tokens)

    def test_say_chunker_streams_six_complete_frames_before_close(self) -> None:
        chunker = StreamingSayChunker(CharacterTokenizer())
        self.assertEqual(chunker.feed(1), [])
        chunks = self.feed_text(chunker, "甲" * 6)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "甲" * 6)
        self.assertTrue(chunker.in_say)
        self.assertEqual(self.feed_text(chunker, "乙" * 3), [])
        chunks = chunker.feed(2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "乙" * 3)

    def test_say_chunker_prefers_punctuation_after_four_frames(self) -> None:
        chunker = StreamingSayChunker(CharacterTokenizer())
        chunker.feed(1)
        chunks = self.feed_text(chunker, "甲乙丙，")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "甲乙丙，")
        self.assertEqual(self.feed_text(chunker, "丁戊"), [])
        chunks = chunker.feed(2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "丁戊")

    def test_edge_fade_removes_sentence_boundary_clicks(self) -> None:
        waveform = np.ones(1_000, dtype=np.float32)
        faded = apply_edge_fade(waveform, sample_rate=1_000, fade_ms=10)
        self.assertIsNot(faded, waveform)
        self.assertEqual(float(faded[0]), 0.0)
        self.assertEqual(float(faded[-1]), 0.0)
        self.assertEqual(float(faded[20]), 1.0)
        self.assertEqual(float(waveform[0]), 1.0)

    def test_unit_decoder_masks_terminal_tokens_before_minimum_length(self) -> None:
        decoder = object.__new__(CosyVoice2UnitDecoderForTasteS)
        torch.nn.Module.__init__(decoder)
        decoder.stop_token_ids = [3, 4, 5]
        scores = torch.tensor([0.0, 1.0, 2.0, 10.0, 9.0, 8.0])

        with patch(
            "taste_s.models.submodules.unit_decoder.nucleus_sampling",
            return_value=torch.tensor([2]),
        ) as sampling:
            decoder._sampling_ids(scores, None, ignore_eos=True)

        masked = sampling.call_args.kwargs["weighted_scores"]
        self.assertTrue(torch.isneginf(masked[decoder.stop_token_ids]).all())
        self.assertFalse(torch.isneginf(scores).any())

    def test_tool_runs_while_initial_speech_decodes(self) -> None:
        decode_started = threading.Event()
        decode_finished = threading.Event()
        phase_two_started_before_decode_finished: list[bool] = []
        tool_call = ToolCall(
            id="call_weather",
            name="weather",
            arguments={"location": "台北"},
            raw={"name": "weather", "arguments": {"location": "台北"}},
        )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            audio_path = output / "input.wav"
            audio_path.touch()
            runtime = DemoRuntime()
            runtime._state = "ready"
            runtime.taste_device = torch.device("cpu")
            runtime.max_tool_rounds = 1
            runtime.paths = RuntimePaths(
                llm=output,
                processor=output,
                taste=output,
                campplus=output,
                reference_glob="",
                output=output,
            )

            def fake_phase(**kwargs) -> dict:
                phase_index = kwargs["phase_index"]
                speech_jobs = []
                calls = [tool_call] if phase_index == 0 else []
                if phase_index == 0:
                    overall_started = kwargs["overall_started"]

                    def decode_initial_speech() -> dict:
                        started = time.perf_counter()
                        decode_started.set()
                        time.sleep(0.18)
                        finished = time.perf_counter()
                        decode_finished.set()
                        return {
                            "chunk": {
                                "sampleRate": 24_000,
                                "decodeSeconds": finished - started,
                            },
                            "waveform": np.zeros(2_400, dtype=np.float32),
                            "sampleRate": 24_000,
                            "firstAudioSeconds": finished - overall_started,
                            "decodeStartedAt": started,
                            "decodeFinishedAt": finished,
                        }

                    speech_jobs.append(
                        kwargs["speech_executor"].submit(decode_initial_speech)
                    )
                else:
                    phase_two_started_before_decode_finished.append(
                        not decode_finished.is_set()
                    )

                raw_output = (
                    "<SAY>我幫您查詢。</SAY>"
                    '<TOOL_CALL>{"name":"weather","arguments":{"location":"台北"}}'
                    "</TOOL_CALL>"
                    if phase_index == 0
                    else "<SAY>今天有雨。</SAY><turn|>"
                )
                return {
                    "requestId": kwargs["request_id"],
                    "phase": phase_index,
                    "cancelled": False,
                    "promptTokens": 10,
                    "generatedTokens": 20,
                    "generationSeconds": 0.01,
                    "phaseSeconds": 0.01,
                    "firstAudioSeconds": None,
                    "tokensPerSecond": 2_000.0,
                    "stoppedOnTurnEnd": phase_index == 1,
                    "stoppedOnToolCall": phase_index == 0,
                    "closedSay": True,
                    "speechText": "我幫您查詢。" if phase_index == 0 else "今天有雨。",
                    "validFrames": 4,
                    "invalidFrames": 0,
                    "rawOutput": raw_output,
                    "assistantHistory": raw_output.replace("<turn|>", ""),
                    "historyUsable": True,
                    "protocol": {},
                    "toolCalls": [call.as_openai() for call in calls],
                    "parsedToolCalls": calls,
                    "sampleRate": None,
                    "audioChunks": [],
                    "waveformsForCombine": [],
                    "speechJobs": speech_jobs,
                    "scheduledAudioChunks": len(speech_jobs),
                }

            runtime._generate_live_phase = fake_phase

            def fake_execute(call: ToolCall) -> ToolResult:
                self.assertTrue(decode_started.wait(timeout=0.1))
                self.assertFalse(decode_finished.is_set())
                time.sleep(0.06)
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    ok=True,
                    response={"spoken_summary": "台北今天有雨。"},
                )

            events: list[dict] = []
            with patch("webdemo.runtime.execute_tool_call", side_effect=fake_execute):
                result = runtime.generate_live_turn(
                    audio_path=audio_path,
                    history=[],
                    settings=TurnSettings(),
                    cancel_event=threading.Event(),
                    progress=events.append,
                )

        tool_event = next(event for event in events if event["type"] == "tool.call")
        self.assertTrue(tool_event["parallelAudioDecode"])
        self.assertEqual(phase_two_started_before_decode_finished, [True])
        self.assertTrue(result["parallelToolAudio"])
        self.assertGreater(result["toolAudioOverlapSeconds"], 0.04)


if __name__ == "__main__":
    unittest.main()
