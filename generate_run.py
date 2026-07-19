# -*- coding: utf-8 -*-
"""
Stage 2 (GPU): generate Chinese STITCH-S narration with gemma-4-31B-it.

Uses vllm_batch.run_batch (one vLLM engine per GPU) instead of the version-broken ray.data.llm.
Output is an eval-input parquet (id, source, user, msg, input) consumed by evaluate_local.py.
Resumable: skips ids already present in --output.
"""
import os, sys, json, argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitch_assemble
import vllm_batch


def build_messages_col(df):
    msgs = [json.dumps(stitch_assemble.build_gen_messages(r), ensure_ascii=False)
            for r in df.to_dict("records")]
    out = df[["id"]].copy()
    out["messages_json"] = msgs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="gen_input.parquet")
    ap.add_argument("--output", default="gen_output.parquet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--raw-out", default="", help="optional checkpoint parquet for raw generations")
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    if args.limit and args.limit < len(df):
        df = df.head(args.limit).copy()

    # resume: drop ids already assembled in output
    done_ids = set()
    if os.path.exists(args.output):
        try:
            done_ids = set(pd.read_parquet(args.output)["id"])
        except Exception:
            done_ids = set()
    todo = df[~df["id"].isin(done_ids)].copy()
    print(f"Total {len(df)}, already done {len(done_ids)}, to generate {len(todo)}")
    if todo.empty:
        print("Nothing to do.")
        return

    msg_df = build_messages_col(todo)
    gen = vllm_batch.run_batch(
        msg_df, model=args.model, max_model_len=args.max_model_len,
        gpu_mem=args.gpu_memory_utilization, max_tokens=args.max_tokens,
        temperature=args.temperature, max_num_seqs=args.max_num_seqs, tag="gen",
    )
    raw_out = args.raw_out or (args.output + ".rawgen.parquet")
    gen.to_parquet(raw_out)
    print(f"Raw generations checkpointed -> {raw_out}")

    merged = todo.merge(gen, on="id", how="left")
    merged["generated_text"] = merged["generated_text"].fillna("")

    records, n_fail = [], 0
    for rec in merged.to_dict("records"):
        asm = stitch_assemble.assemble(rec, rec["generated_text"])
        if asm is None:
            n_fail += 1
            continue
        records.append(asm)
    new_df = pd.DataFrame(records)

    if os.path.exists(args.output) and done_ids:
        prev = pd.read_parquet(args.output)
        new_df = pd.concat([prev, new_df], ignore_index=True).drop_duplicates(subset=["id"], keep="first")
    new_df.to_parquet(args.output)
    print(f"Assembled {len(records)} new STITCH-S records ({n_fail} invalid/dropped). "
          f"Total in {args.output}: {len(new_df)}")


if __name__ == "__main__":
    main()
