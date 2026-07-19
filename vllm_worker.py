# -*- coding: utf-8 -*-
"""
Single-GPU vLLM batch worker. Reads a parquet of chat requests, runs them through one
vLLM engine, writes {id, generated_text}. One of these is launched per GPU by vllm_batch.py.

Input parquet columns:  id (str), messages_json (str: JSON chat messages)
Sampling is uniform across the shard (passed via CLI).
"""
import os, json, argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams, TokensPrompt

    df = pd.read_parquet(args.inp)
    if df.empty:
        pd.DataFrame(columns=["id", "generated_text"]).to_parquet(args.out)
        print(f"[worker {os.environ.get('CUDA_VISIBLE_DEVICES')}] empty shard, done.")
        return

    conversations = [json.loads(m) for m in df["messages_json"]]
    ids = list(df["id"])

    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )

    # Tokenize each chat ourselves and pass EXACT token ids via TokensPrompt, so vLLM does not
    # re-tokenize (its multimodal gemma4 path counts ~1.5K tokens more than a standalone
    # apply_chat_template, which previously slipped over-budget prompts past a string guard and
    # crashed the whole batch). Over-budget prompts are head+tail truncated at the id level.
    tok = llm.get_tokenizer()
    budget = args.max_model_len - args.max_tokens - 16
    prompts = []
    n_trunc = 0
    for conv in conversations:
        # render to string then tokenize -> a clean flat list[int]
        # (apply_chat_template(tokenize=True) returns a BatchEncoding here, not a list).
        s = tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        tok_ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(tok_ids) > budget:
            head = int(budget * 0.6)
            tail = budget - head
            tok_ids = tok_ids[:head] + tok_ids[-tail:]
            n_trunc += 1
        prompts.append(TokensPrompt(prompt_token_ids=tok_ids))
    if n_trunc:
        print(f"[worker gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}] truncated {n_trunc} over-long prompts (token-level)")

    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)
    outs = llm.generate(prompts, sp)
    texts = [o.outputs[0].text if o.outputs else "" for o in outs]
    pd.DataFrame({"id": ids, "generated_text": texts}).to_parquet(args.out)
    print(f"[worker gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}] wrote {len(texts)} -> {args.out}")


if __name__ == "__main__":
    main()
