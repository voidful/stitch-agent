---
language:
- zh
license: other
task_categories:
- audio-to-audio
- text-to-speech
dataset_info:
  features:
  - name: audio
    dtype:
      audio:
        sampling_rate: 24000
  - name: text
    dtype: string
  - name: record_id
    dtype: string
  - name: seg_index
    dtype: int32
  - name: source
    dtype: string
  - name: cer
    dtype: float32
  - name: accepted
    dtype: bool
  - name: duration
    dtype: float32
  - name: lufs_after
    dtype: float32
  - name: speaker
    dtype: string
  - name: text_token_ids
    sequence: int32
  - name: codec_indices
    sequence:
      sequence: int32
  - name: codec_num_frames
    dtype: int32
  - name: codec_num_codebooks
    dtype: int32
  - name: codec_codebook_size
    dtype: int32
  - name: codec_model
    dtype: string
  - name: text_tokenizer
    dtype: string
  - name: codec_conditioning
    dtype: string
  splits:
  - name: train
    num_bytes: 3474551.0
    num_examples: 10
  download_size: 3477594
  dataset_size: 3474551.0
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---

# agent-sft-stitch-zh-tts Taste-S codec sample

Ten accepted synthesized clips sampled from
[voidful/agent-sft-stitch-zh-tts](https://huggingface.co/datasets/voidful/agent-sft-stitch-zh-tts),
encoded with
[andybi7676/taste-s-en-zhtw-small-gemma4](https://huggingface.co/andybi7676/taste-s-en-zhtw-small-gemma4).

Extraction follows IntelliGen's `stage1_extract_taste.py`: the 24 kHz source
audio is resampled to 16 kHz and converted to 80-bin cool-whisper features.
The encoder is conditioned on the external transcript tokenized with the Gemma
4 tokenizer, with streaming disabled.

`codec_indices` has shape `[codec_num_frames, 16]`. A frame corresponds to one
conditioned text token, not a fixed-rate audio frame. Each of the 16 FSQ
codebooks has 6,561 possible indices (`0..6560`). This repository is only a
10-row validation sample before full-dataset extraction.
