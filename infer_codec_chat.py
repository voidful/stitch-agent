#!/usr/bin/env python3
"""Run one Gemma 4 Taste-codec chat turn and validate its speech frames."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)


BASE_VOCAB_SIZE = 262_144
NUM_CODEBOOKS = 16
CODEBOOK_SIZE = 6_561
SYSTEM_PROMPT = (
    "你是一位台灣繁體中文語音助理，使用 STITCH-S 多輪工具工作流。"
    "第一個助理回覆必須立刻以 <SAY> 開頭。只有 <SAY>...</SAY> 內是合成語音，"
    "每個文字 token 後依序輸出 a 到 p 十六組 Taste-S FSQ code。"
    "不使用 Gemma 原生 audio tags。[SOPR]...[EOPR] 是模型的內部 reasoning，"
    "工具呼叫使用 <TOOL_CALL> 標記。"
    "以 <TOOL_RESULT> 標記的 user turn 是環境提供的工具結果，不可由助理自行生成。"
    "每個 <SAY> 只能說一句口語短句，只保留當下最重要的資訊，"
    "必須控制在二十五個文字 token 左右，不可逐項念出完整工具結果。"
    "需要工具時，第一個 <SAY> 必須逐字只說「我幫您查一下。」，"
    "不得改寫、加稱呼或補充任務內容，緊接著輸出 <TOOL_CALL>，"
    "不可等工具結果後才第一次開口。"
    "若工具結果含 spoken_segments，必須依序為每個元素輸出一個獨立 <SAY>，"
    "每段逐字照說，不可加前言、結語或其他數值。"
    "若工具結果只有 spoken_summary 而沒有 spoken_segments，"
    "下一個 <SAY> 必須只說 spoken_summary，不可增加其他數值或說明。"
)


class StopOnTokenSequence(StoppingCriteria):
    def __init__(self, stop_ids: list[int]):
        self.stop_ids = stop_ids

    def __call__(self, input_ids: torch.LongTensor, scores, **kwargs) -> bool:
        if input_ids.shape[1] < len(self.stop_ids):
            return False
        return input_ids[0, -len(self.stop_ids) :].tolist() == self.stop_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ckpt_e4b_taste_codec_sft_36k")
    parser.add_argument("--prompt", default="今天天氣如何")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--output", default="inference_weather_e4b.json")
    return parser.parse_args()


def find_sequence(values: list[int], pattern: list[int], start: int = 0) -> int:
    for index in range(start, len(values) - len(pattern) + 1):
        if values[index : index + len(pattern)] == pattern:
            return index
    return -1


def analyze_speech(tokenizer, generated_ids: list[int]) -> dict:
    say_start_ids = tokenizer.encode("<SAY>", add_special_tokens=False)
    say_end_ids = tokenizer.encode("</SAY>", add_special_tokens=False)
    speech_segments = []
    cursor = 0
    while True:
        say_start = find_sequence(generated_ids, say_start_ids, cursor)
        if say_start < 0:
            break
        content_start = say_start + len(say_start_ids)
        say_end = find_sequence(generated_ids, say_end_ids, content_start)
        content_end = say_end if say_end >= 0 else len(generated_ids)
        content = generated_ids[content_start:content_end]
        text_ids: list[int] = []
        valid_frames = 0
        invalid_frames = 0
        position = 0
        while position < len(content):
            text_id = content[position]
            if text_id >= BASE_VOCAB_SIZE:
                invalid_frames += 1
                position += 1
                continue
            if position + NUM_CODEBOOKS >= len(content):
                invalid_frames += 1
                break
            codes = content[position + 1 : position + 1 + NUM_CODEBOOKS]
            expected_codebooks = [
                (token_id - BASE_VOCAB_SIZE) // CODEBOOK_SIZE
                if token_id >= BASE_VOCAB_SIZE
                else -1
                for token_id in codes
            ]
            if expected_codebooks != list(range(NUM_CODEBOOKS)):
                invalid_frames += 1
                position += 1
                continue
            text_ids.append(text_id)
            valid_frames += 1
            position += 1 + NUM_CODEBOOKS
        speech_segments.append(
            {
                "closed_say": say_end >= 0,
                "valid_frames": valid_frames,
                "invalid_frames": invalid_frames,
                "speech_text": tokenizer.decode(text_ids, skip_special_tokens=False),
            }
        )
        if say_end < 0:
            break
        cursor = say_end + len(say_end_ids)

    if not speech_segments:
        return {
            "has_say": False,
            "closed_say": False,
            "valid_frames": 0,
            "invalid_frames": 0,
            "speech_text": "",
            "speech_segments": [],
        }
    return {
        "has_say": True,
        "closed_say": all(segment["closed_say"] for segment in speech_segments),
        "valid_frames": sum(segment["valid_frames"] for segment in speech_segments),
        "invalid_frames": sum(segment["invalid_frames"] for segment in speech_segments),
        "speech_text": "\n".join(
            segment["speech_text"] for segment in speech_segments
        ),
        "speech_segments": speech_segments,
    }


def main() -> None:
    args = parse_args()
    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens must be positive")

    model_path = Path(args.model).expanduser().resolve()
    print(f"Loading tokenizer from {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT + "\n\n可用工具：\n[]",
        },
        {"role": "user", "content": args.prompt},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")

    print(f"Loading model on {args.device}", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation=args.attn,
        device_map={"": args.device},
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    inputs = {name: value.to(args.device) for name, value in inputs.items()}
    stop_ids = tokenizer.encode("<turn|>", add_special_tokens=False)

    print(
        f"Generating for {inputs['input_ids'].shape[1]} prompt tokens "
        f"(max_new_tokens={args.max_new_tokens})",
        flush=True,
    )
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            stopping_criteria=StoppingCriteriaList(
                [StopOnTokenSequence(stop_ids)]
            ),
        )
    elapsed = time.perf_counter() - started
    generated_ids = output[0, inputs["input_ids"].shape[1] :].tolist()
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=False)
    analysis = analyze_speech(tokenizer, generated_ids)
    result = {
        "model": str(model_path),
        "prompt": args.prompt,
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "generated_tokens": len(generated_ids),
        "elapsed_seconds": elapsed,
        "tokens_per_second": len(generated_ids) / elapsed,
        "stopped_on_turn_end": generated_ids[-len(stop_ids) :] == stop_ids,
        **analysis,
        "raw_output": raw_output,
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== Speech text ===", flush=True)
    print(result["speech_text"], flush=True)
    print("\n=== Validation ===", flush=True)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "raw_output"},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    print("\n=== Raw output ===", flush=True)
    print(raw_output, flush=True)


if __name__ == "__main__":
    main()
