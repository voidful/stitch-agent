# Stitch Agent

Stitch Agent is a speech-first Gemma 4 agent that interleaves natural-language
text with Taste-S codec tokens. It includes the data preparation, vocabulary
expansion, SFT, inference, evaluation, and low-latency browser demo used for the
Traditional Chinese codec-chat experiments.

The model output format separates audible speech, reasoning, and tools:

```text
<SAY>正在幫你查詢今天的天氣。<a_...>...</SAY>
[SOPR]...
<TOOL_CALL>{"name":"weather","arguments":{"location":"台北"}}</TOOL_CALL>
```

Only content inside `<SAY>` is synthesized. Each text position carries 16 FSQ
codes. Gemma's vocabulary is expanded with `16 x 6561 = 104,976` codec special
tokens named `<a_0>` through the codebook-specific ranges.

[Documentation](docs) · [Dependencies](requirements.txt) · [Model card](model_card.md) · [Evaluation](evaluate.py)

## Repository Layout

| Path | Purpose |
| --- | --- |
| `build_*`, `extract_*`, `prepare_*` | Dataset construction and Taste-S codec extraction |
| `expand_gemma4_codec_vocab.py` | Add the 104,976 codec tokens to Gemma E2B |
| `train_codec_sft.py` | Codec-chat supervised fine-tuning |
| `infer_codec_chat.py` | Gemma codec-chat inference |
| `decode_taste_codec_audio.py` | Taste-S codec-to-waveform decoding |
| `webdemo/` | FastAPI/WebSocket live voice interface |
| `evaluate*`, `stitch_*` | STITCH generation and evaluation utilities |
| `patches/` | Local compatibility changes for the pinned IntelliGen revision |

Large datasets, checkpoints, generated audio, and training outputs are not
stored in this Git repository. Keep them on local storage or Hugging Face.

## Check a live input without a model

From the repository root, use the standard library to check the framing
of one client message. This does not open a socket, microphone or file.

```bash
python -m webdemo.pcm_protocol --milliseconds 20 --json
```

A 20 ms frame at 16 kHz contains 320 signed little-endian mono samples,
or 640 bytes. The browser sends **raw PCM**. The server sends a different
format with a header. See the [live protocol and offline checks](webdemo/README.md#client-input)
for the session event, a minimal sender example and error recovery.

## Requirements

- Linux and Python 3.12
- CUDA-capable PyTorch; two GPUs are recommended for the live demo
- `transformers >= 5.5.0` for Gemma 4
- A Hugging Face account with access to the required model checkpoints

Create the environment and fetch the pinned IntelliGen dependency:

```bash
python3.12 -m venv .venv-taste
source .venv-taste/bin/activate
python -m pip install --upgrade pip
./scripts/bootstrap_intelligen.sh
python -m pip install -e "./IntelliGen[taste]"
python -m pip install -r requirements.txt
hf auth login
```

Install the CUDA build of PyTorch appropriate for the host before installing
the remaining requirements when the default PyPI wheel is not suitable.

Relevant Hugging Face resources:

- Source conversations:
  `voidful/agent-sft-stitch-zh-tts`
- Codec-chat dataset:
  `voidful/agent-sft-stitch-zh-tts-taste-codec-chat-sample`
- Taste-S decoder:
  `andybi7676/taste-s-en-zhtw-small-gemma4`

## Live Demo

Configure the model paths. Local directories and Hugging Face snapshots are both
supported:

```bash
export DEMO_LLM_MODEL=/path/to/codec-chat-checkpoint
export DEMO_GEMMA_PROCESSOR=/path/to/base-gemma4
export DEMO_TASTE_MODEL=/path/to/taste-s-en-zhtw-small-gemma4
export DEMO_LLM_DEVICE=cuda:0
export DEMO_TASTE_DEVICE=cuda:1
export DEMO_PORT=8020
```

Start the HTTPS-share demo:

```bash
./webdemo/start_live.sh
```

Use local-only mode when TLS microphone access is not needed:

```bash
./webdemo/start_live.sh --no-share
```

The browser sends 16 kHz mono PCM input over WebSocket. During generation, every
4–6 complete codec frames inside `<SAY>` is submitted to Taste immediately.
The server returns 24 kHz PCM packets over the same WebSocket, and an
AudioWorklet jitter buffer provides ordered playback without WAV fetches.
Tool execution can overlap with speech decoding and playback.

See [`webdemo/README.md`](webdemo/README.md) for runtime controls and architecture
details.

## Training

The main pipeline is:

1. Extract Taste-S FSQ codes with `extract_taste_codec_full.py`.
2. Build multi-turn interleaved records with
   `build_multiturn_codec_sft_full.py`.
3. Expand the Gemma E2B tokenizer/model with
   `expand_gemma4_codec_vocab.py`.
4. Fine-tune E2B with `train_codec_sft.py`.
5. Continue fine-tuning the E4B model with `run_e4b_after_e2b.sh`.

The shell scripts contain the experiment defaults used on this machine. Override
their model, dataset, output, and device paths for another environment.

## Tests

```bash
source .venv-taste/bin/activate
python -m unittest discover -s webdemo -p "test_*.py"
```

The protocol tests cover streaming SAY chunking, tool-call events, PCM packet
framing, and live runtime behavior.
