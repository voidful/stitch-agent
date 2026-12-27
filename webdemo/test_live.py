from __future__ import annotations

import unittest

import numpy as np

from webdemo.live import EnergyVad, VadConfig


class EnergyVadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(7)

    def pcm_chunk(self, rms: float, milliseconds: int = 20) -> bytes:
        sample_count = round(16_000 * milliseconds / 1_000)
        if rms == 0:
            samples = np.zeros(sample_count, dtype=np.float32)
        else:
            samples = self.rng.standard_normal(sample_count).astype(np.float32)
            samples *= rms / float(np.sqrt(np.mean(samples * samples)))
            samples = np.clip(samples, -0.99, 0.99)
        return (samples * 32767).astype("<i2").tobytes()

    def feed_for(
        self,
        vad: EnergyVad,
        rms: float,
        milliseconds: int,
    ) -> tuple[list[dict], list[bytes]]:
        events: list[dict] = []
        utterances: list[bytes] = []
        for _ in range(milliseconds // 20):
            chunk_events, utterance = vad.feed(self.pcm_chunk(rms))
            events.extend(chunk_events)
            if utterance is not None:
                utterances.append(utterance)
        return events, utterances

    def test_malformed_frame_does_not_advance_speech_detection(self) -> None:
        vad = EnergyVad(VadConfig())
        before = vad.noise_floor
        with self.assertRaises(ValueError):
            vad.feed(self.pcm_chunk(0.1) + b"\x80")
        self.assertEqual(vad.noise_floor, before)
        self.assertFalse(vad.in_speech)
        self.assertEqual(vad.feed(self.pcm_chunk(0)), ([], None))
        for config in [{"channels": 2}, {"format": "f32le"}, {"sampleRate": 16000.1}]:
            with self.assertRaises(ValueError):
                VadConfig.from_payload(config)

    def test_default_profile_ignores_quiet_distant_audio(self) -> None:
        vad = EnergyVad(VadConfig())

        events, utterances = self.feed_for(vad, rms=0.02, milliseconds=2_000)

        self.assertFalse(vad.in_speech)
        self.assertEqual(events, [])
        self.assertEqual(utterances, [])

    def test_unconfirmed_loud_background_sound_does_not_open_turn(self) -> None:
        vad = EnergyVad(VadConfig())

        loud_events, _ = self.feed_for(vad, rms=0.05, milliseconds=240)
        quiet_events, utterances = self.feed_for(vad, rms=0, milliseconds=800)

        self.assertEqual(loud_events + quiet_events, [])
        self.assertEqual(utterances, [])

    def test_near_sustained_speech_opens_and_closes_turn(self) -> None:
        vad = EnergyVad(VadConfig())

        speech_events, _ = self.feed_for(vad, rms=0.05, milliseconds=520)
        silence_events, utterances = self.feed_for(vad, rms=0, milliseconds=720)
        events = speech_events + silence_events

        self.assertEqual([event["type"] for event in events], [
            "vad.speech.start",
            "vad.speech.end",
        ])
        self.assertEqual(len(utterances), 1)
        self.assertGreater(len(utterances[0]), 0)

    def test_payload_cannot_restore_overly_sensitive_threshold(self) -> None:
        config = VadConfig.from_payload(
            {
                "vadThreshold": 0.001,
                "speechStartMs": 20,
                "minUtteranceMs": 50,
            }
        )

        self.assertEqual(config.threshold, 0.008)
        self.assertEqual(config.speech_start_ms, 100)
        self.assertEqual(config.min_utterance_ms, 200)


if __name__ == "__main__":
    unittest.main()
