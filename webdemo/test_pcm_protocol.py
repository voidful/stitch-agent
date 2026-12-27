from __future__ import annotations

import unittest

from webdemo.pcm_protocol import (
    PCM_PACKET_HEADER,
    PCM_PACKET_MAGIC,
    PCM_PACKET_MILLISECONDS,
    PCM_PACKET_VERSION,
    check_input_format,
    encode_pcm_packet,
    input_samples,
    iter_pcm_packets,
)


class PcmProtocolTests(unittest.TestCase):
    def test_input_is_headerless_at_variable_frame_sizes(self) -> None:
        check_input_format(16000, 1, "S16LE")
        for n in (160, 320, 341, 640):
            self.assertEqual(input_samples(b"\0\0" * n), n)
        # These are also two valid samples, not a full STPC header.
        self.assertEqual(input_samples(b"STPC"), 2)

    def test_rejects_output_packets_and_invalid_input_before_decode(self) -> None:
        packet = encode_pcm_packet(
            {"requestId": "0123456789ab", "sampleRate": 24000, "sequence": 0}, b"\0\0"
        )
        for bad in [b"", b"\1", b"\0\1\2", packet, b"RIFF0000WAVE"]:
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                input_samples(bad)
        for metadata in [(48000, 1, "s16le"), (16000, 2, "s16le"), (16000, 1, "float32")]:
            with self.assertRaises(ValueError):
                check_input_format(*metadata)

    def test_packet_header_identifies_audio_chunk(self) -> None:
        pcm = b"\x01\x00\xff\x7f\x00\x80"
        packet = encode_pcm_packet(
            {
                "requestId": "0123456789ab",
                "sampleRate": 24_000,
                "sequence": 7,
            },
            pcm,
        )

        header = PCM_PACKET_HEADER.unpack_from(packet)
        self.assertEqual(header[0], PCM_PACKET_MAGIC)
        self.assertEqual(header[1], PCM_PACKET_VERSION)
        self.assertEqual(header[2], 1)
        self.assertEqual(header[3], PCM_PACKET_HEADER.size)
        self.assertEqual(header[4], 24_000)
        self.assertEqual(header[5], 7)
        self.assertEqual(header[6], 3)
        self.assertEqual(header[7], b"0123456789ab")
        self.assertEqual(packet[PCM_PACKET_HEADER.size :], pcm)

    def test_packet_rejects_partial_int16_sample(self) -> None:
        with self.assertRaisesRegex(ValueError, "complete samples"):
            encode_pcm_packet(
                {
                    "requestId": "0123456789ab",
                    "sampleRate": 24_000,
                    "sequence": 1,
                },
                b"\x00",
            )

    def test_long_chunk_is_split_into_low_latency_packets(self) -> None:
        sample_rate = 24_000
        samples = sample_rate * 2 + 17
        pcm = b"\x00\x00" * samples
        payload = {
            "requestId": "0123456789ab",
            "sampleRate": sample_rate,
            "sequence": 3,
        }

        packets = list(iter_pcm_packets(payload, pcm))
        reconstructed = b"".join(
            packet[PCM_PACKET_HEADER.size :] for packet in packets
        )
        packet_samples = round(
            sample_rate * PCM_PACKET_MILLISECONDS / 1_000
        )

        self.assertGreater(len(packets), 1)
        self.assertTrue(
            all(
                len(packet) <= PCM_PACKET_HEADER.size + packet_samples * 2
                for packet in packets
            )
        )
        self.assertEqual(reconstructed, pcm)


if __name__ == "__main__":
    unittest.main()
