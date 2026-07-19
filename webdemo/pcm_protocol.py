from __future__ import annotations

import struct
from collections.abc import Iterator


PCM_PACKET_MAGIC = b"STPC"
PCM_PACKET_VERSION = 1
PCM_PACKET_MILLISECONDS = 40
PCM_PACKET_HEADER = struct.Struct("<4sBBHIII12s")


def pcm_packet_samples(sample_rate: int) -> int:
    return max(1, round(sample_rate * PCM_PACKET_MILLISECONDS / 1_000))


def pcm_packet_count(sample_count: int, sample_rate: int) -> int:
    packet_samples = pcm_packet_samples(sample_rate)
    return (sample_count + packet_samples - 1) // packet_samples


def encode_pcm_packet(payload: dict, pcm: bytes) -> bytes:
    if len(pcm) % 2:
        raise ValueError("PCM S16LE payload must contain complete samples")
    request_id = str(payload["requestId"]).encode("ascii")
    if len(request_id) != 12:
        raise ValueError("Live request id must be 12 ASCII bytes")
    header = PCM_PACKET_HEADER.pack(
        PCM_PACKET_MAGIC,
        PCM_PACKET_VERSION,
        1,
        PCM_PACKET_HEADER.size,
        int(payload["sampleRate"]),
        int(payload["sequence"]),
        len(pcm) // 2,
        request_id,
    )
    return header + pcm


def iter_pcm_packets(payload: dict, pcm: bytes) -> Iterator[bytes]:
    packet_bytes = pcm_packet_samples(int(payload["sampleRate"])) * 2
    for offset in range(0, len(pcm), packet_bytes):
        yield encode_pcm_packet(payload, pcm[offset : offset + packet_bytes])
