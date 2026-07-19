# -*- coding: utf-8 -*-
"""
Build a tokenized SFT dataset for full finetuning gemma-4-E4B-it on agent-sft-stitch-zh.

Each example:
  system  = STITCH-S instructions + the record's available_tools
  user    = the Chinese user utterance
  assistant = the STITCH-S trajectory (msg)

Loss is computed ONLY on tokens the model should generate: the prompt is masked, and every
<TOOL_RESULT>...</TOOL_RESULT> span inside the assistant turn is masked too (tool results are
injected by the environment at inference, not produced by the model).

Outputs a HF dataset saved to disk with columns: input_ids, labels, length.
"""
import os, re, json, argparse
import datasets
from transformers import AutoTokenizer

STITCH_SYS = (
    "你是一位台灣繁體中文語音助理，採用 STITCH-S speech-first 策略：在工具結果回來之前，先用安全、口語的話回應使用者；"
    "工具結果回來後再逐步更新答覆。每個 spoken 片段都會被 TTS 直接念出，必須口語自然、簡短，不可念出指令、路徑、網址、email、程式碼、訂單號或符號，"
    "數字與時間要用念得出來的口說形式。\n"
    "格式：用 [SOPR] 與 [EOPR] 包住不會被念出的內部推理；用 <TOOL_CALL>{\"name\":...,\"arguments\":{...}}</TOOL_CALL> 呼叫工具；"
    "工具回傳會以 <TOOL_RESULT>{...}</TOOL_RESULT> 提供；全部完成後用 [EOR] 結束。第一個 [SOPR] 之前必須先有一句對客的安全開場 spoken。"
)

TOOL_RESULT_RE = re.compile(r"<TOOL_RESULT>.*?</TOOL_RESULT>", re.DOTALL)


def build_messages(rec):
    meta = json.loads(rec["input"]) if isinstance(rec["input"], str) else rec["input"]
    tools = meta.get("available_tools") or []
    sys_text = STITCH_SYS + "\n\n可用工具：\n" + json.dumps(tools, ensure_ascii=False)
    return (
        [{"role": "system", "content": sys_text},
         {"role": "user", "content": rec["user"]}],
        rec["msg"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="voidful/agent-sft-stitch-zh")
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--out", default="sft_tokenized")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--num-proc", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ds = datasets.load_dataset(args.repo, split=args.split)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"Loaded {len(ds)} records.")

    def encode(rec):
        msgs, assistant = build_messages(rec)
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full_msgs = msgs + [{"role": "assistant", "content": assistant}]
        full_text = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        # prompt_text should be a prefix of full_text; fall back to index search otherwise
        if full_text.startswith(prompt_text):
            prompt_char_len = len(prompt_text)
        else:
            idx = full_text.find(assistant[:40])
            prompt_char_len = idx if idx > 0 else len(prompt_text)

        enc = tok(full_text, return_offsets_mapping=True, add_special_tokens=False)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        # tool-result char spans (in full_text)
        tr_spans = [(m.start(), m.end()) for m in TOOL_RESULT_RE.finditer(full_text)]

        labels = []
        for tid, (a, b) in zip(ids, offsets):
            masked = False
            if b <= prompt_char_len:           # inside the prompt
                masked = True
            elif a == b == 0:                  # special token w/o span
                masked = True
            else:
                for (s, e) in tr_spans:        # inside a tool result
                    if a < e and b > s:
                        masked = True
                        break
            labels.append(-100 if masked else tid)
        return {"input_ids": ids, "labels": labels, "length": len(ids)}

    cols = ds.column_names
    tds = ds.map(encode, remove_columns=cols, num_proc=args.num_proc, desc="tokenizing")

    # drop over-length examples (truncating would cut the supervised final answer / [EOR])
    before = len(tds)
    tds = tds.filter(lambda ex: ex["length"] <= args.max_len, num_proc=args.num_proc)
    # also drop any example with no supervised tokens (shouldn't happen, but be safe)
    tds = tds.filter(lambda ex: any(x != -100 for x in ex["labels"]), num_proc=args.num_proc)
    print(f"Dropped {before - len(tds)} over-length/empty examples (max_len={args.max_len}).")

    lens = tds["length"]
    import statistics as st
    lens_sorted = sorted(lens)
    p = lambda q: lens_sorted[int(q * (len(lens_sorted) - 1))]
    print(f"\nlength tokens: mean {st.mean(lens):.0f} | p50 {p(.5)} | p90 {p(.9)} | "
          f"p99 {p(.99)} | max {max(lens)} | truncated_at_max {sum(1 for x in lens if x>=args.max_len)}")
    # supervised-token coverage sanity
    sup = sum(sum(1 for x in lab if x != -100) for lab in tds.select(range(min(200, len(tds))))["labels"])
    print(f"avg supervised tokens (first 200): {sup/ min(200,len(tds)):.0f}")

    if args.analyze_only:
        print("analyze-only; not saving.")
        return
    tds.save_to_disk(args.out)
    print(f"Saved tokenized dataset -> {args.out}  ({len(tds)} examples)")


if __name__ == "__main__":
    main()
