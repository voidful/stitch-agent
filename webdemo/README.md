# STITCH-S Live

Continuous native audio demo for the fine-tuned Gemma 4 codec-chat model and
Taste-S decoder. The browser streams 16 kHz mono PCM over WebSocket; the server
applies adaptive VAD and sends each utterance directly through Gemma's audio
tower. While `<SAY>` is still being generated, every 4–6 complete codec frames
are submitted to Taste-S instead of waiting for `</SAY>`.

Taste decoding runs on a serial background queue on its own GPU. The runtime
can execute tool I/O while earlier speech chunks are decoding or playing, then
generate result speech without waiting for playback to finish. The server
streams each decoded waveform as 40 ms PCM S16LE WebSocket packets. An
AudioWorklet jitter buffer keeps chunks ordered and removes the WAV fetch path.
When a trusted tool provides `spoken_segments`, constrained decoding fixes the
text and sentence boundaries while leaving all 16 codec slots per text token
for Gemma to predict. This prevents verbose tool-result paraphrases from
delaying the next playable sentence.

Tool results may include a compact `spoken_summary`; the full structured result
remains available in tool events while Gemma receives the shorter
speech-oriented payload.

The decoder accepts both dataset codec frames and Gemma-generated frames through
the same FSQ reconstruction path. A streaming chunker validates each 17-token
frame (one text token plus 16 codec slots) before dispatch. Short chunks reduce
time to first audio; crossfades suppress joins between independently decoded
waveforms.

The live session supports multi-turn audio history, automatic turn detection,
staged playback, barge-in cancellation, and bounded STITCH-S tool execution.
Live capture uses a near-field VAD profile: browser automatic gain is disabled,
voice isolation is requested when available, low-frequency rumble is filtered,
and adaptive RMS hysteresis requires sustained speech before opening a turn.
This keeps quiet or distant background audio from interrupting the conversation.
The model receives tools in the same system-message format used during SFT.
When it emits `<TOOL_CALL>`, the runtime stops generation, executes the tool,
adds an environment-owned `<TOOL_RESULT>` user turn, and continues speech
generation. WebSocket tool events carry OpenAI-compatible `tool_calls` and
`role: "tool"` payloads. The voice path does not use a separate ASR or TTS
service.

The bundled `weather` function uses Open-Meteo without an API key. Configure
the bounded loop and network timeout with:

```bash
export DEMO_MAX_TOOL_ROUNDS=3
export DEMO_TOOL_TIMEOUT_SECONDS=12
```

## Client input

Run these from the repository root. The checker only needs Python.
The first two commands construct silence in memory. The last one checks
a single local message before transmission.

```bash
python -m webdemo.pcm_protocol
python -m webdemo.pcm_protocol --milliseconds 40 --json
python -m webdemo.pcm_protocol --input frame.pcm
```

| Direction | WebSocket payload | Time and size |
| --- | --- | --- |
| Client to `/ws/live` | Raw signed 16-bit little-endian mono PCM at 16,000 Hz | 10, 20 and 40 ms are 160, 320 and 640 samples, or 320, 640 and 1,280 bytes |
| Server to client | 32-byte `STPC` header followed by PCM S16LE at the announced rate | 40 ms per output packet, except a possible shorter last packet |

The client frame length can vary. The browser downsamples each input
buffer and sends the complete PCM samples. Do not add a WAV container,
a server header, a JSON wrapper or Base64. Raw bytes cannot establish the
actual sample rate, channels or sample format. Verify those at capture.
The checker rejects empty or partial samples and recognizable WAV or STPC
headers. A successful framing check does not measure speech quality.

### Send a synthetic frame

For a connected client, wait for `session.ready` and send this text event.
The server also accepts the existing client defaults when the audio fields are omitted.

```json
{"type":"session.start","audio":{"sampleRate":16000,"channels":1,"format":"s16le"}}
```

After `session.started` use one binary message per chunk. This example assumes
an asynchronous WebSocket client named `socket` with a `send` method.

```python
import struct

frame = struct.pack("<320h", *([0] * 320))
assert len(frame) == 640
await socket.send(frame)
```

Silence alone does not start a speech turn. Finish by sending the text
event `{"type":"session.stop"}`. For `error` events, check the `code`.
An `invalid_session` or `invalid_json` event leaves the current session
unchanged. Correct the configuration or event and retry. An `invalid_pcm`
event discards just that entire message, so the next complete frame is
accepted on the same connection. Discarded samples are not carried over.

## Run With HTTPS Share

```bash
cd /path/to/stitch-agent
./webdemo/start_live.sh
```

The command prints local and temporary `gradio.live` URLs. The HTTPS URL is
required when a remote browser needs microphone access. Use local-only mode with:

```bash
./webdemo/start_live.sh --no-share
```

For a service that survives the launching terminal, use:

```bash
./webdemo/start_live_detached.sh
tail -f webdemo/live.log
./webdemo/stop_live_detached.sh
```

The legacy text-prompt Gradio interface remains available through
`./webdemo/start.sh`.

## Runtime

Gemma E4B runs on `cuda:0` and Taste-S on `cuda:1` by default. The Gemma
processor is loaded from the unexpanded base checkpoint and paired with the
fine-tuned codec tokenizer after verifying that `<|audio|>` has the same token
ID in both vocabularies.

```bash
export DEMO_LLM_DEVICE=cuda:0
export DEMO_TASTE_DEVICE=cuda:1
export DEMO_LLM_MODEL=/path/to/codec-checkpoint
export DEMO_GEMMA_PROCESSOR=/path/to/base-gemma4
export DEMO_TASTE_MODEL=/path/to/taste-s
export DEMO_PORT=8020
export DEMO_SHARE=1
```

For the local E2B checkpoint:

```bash
DEMO_LLM_MODEL=ckpt_e2b_taste_codec_sft_36k \
DEMO_GEMMA_PROCESSOR=gemma4_e2b_base \
./webdemo/start_live.sh
```

The bundled Noto Sans CJK TC web font is distributed under the SIL Open Font
License 1.1; see `static/NotoSansCJK-LICENSE.txt`. The bundled Lucide browser
build is distributed under the ISC license; see `static/lucide-LICENSE.txt`.
