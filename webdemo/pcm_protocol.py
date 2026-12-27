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


def check_input_format(sample_rate=16_000, channels=1, encoding="s16le") -> None:
    """Validate declared input metadata. Raw PCM carries no format header."""
    if sample_rate not in (16_000, "16000"):
        raise ValueError("Live audio must be 16 kHz PCM (sampleRate 16000)")
    if isinstance(channels, bool) or channels not in (1, "1"):
        raise ValueError("Live audio must be mono (channels 1)")
    if str(encoding).lower() != "s16le":
        raise ValueError("Use signed 16-bit little-endian PCM (format s16le)")


def input_samples(chunk: bytes) -> int:
    if not chunk or len(chunk) % 2:
        raise ValueError("Send nonempty, even-length PCM frames with complete 16-bit samples")
    if chunk.startswith(b"RIFF") and chunk[8:12] == b"WAVE":
        raise ValueError("Decode WAV first, then send raw PCM without the file header")
    if (len(chunk) >= PCM_PACKET_HEADER.size and chunk.startswith(PCM_PACKET_MAGIC)
            and chunk[4:8] == struct.pack("<BBH", PCM_PACKET_VERSION, 1, PCM_PACKET_HEADER.size)):
        raise ValueError("STPC identifies the server output. Send raw PCM without an STPC header")
    return len(chunk) // 2


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Inspect one client PCM message offline. No server or model required.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, help="one binary WebSocket payload, without a container")
    group.add_argument("--milliseconds", type=int, default=20, help="duration of a synthetic silent frame (default 20)")
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        check_input_format(args.sample_rate, args.channels)
        if args.input is None:
            if not 1 <= args.milliseconds <= 1000:
                parser.error("Use 1 to 1000 milliseconds for a synthetic frame")
            chunk = bytes(args.sample_rate * args.milliseconds // 1000 * 2)
        else:
            chunk = args.input.read_bytes()
        count = input_samples(chunk)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    info = dict(format="s16le", sampleRate=16_000, channels=1, samples=count, bytes=len(chunk),
                milliseconds=count / 16, synthetic=args.input is None)
    if args.json:
        print(json.dumps(info))
    else:
        print("Synthetic silence" if info["synthetic"] else "Local frame")
        print(f"16 kHz mono S16LE · {count} samples · {len(chunk)} bytes · {count / 16:g} ms")
        print("Framing checked only. Confirm the source rate, channels and encoding at capture.")


if __name__ == "__main__":
    main()
