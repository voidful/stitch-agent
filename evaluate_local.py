# -*- coding: utf-8 -*-
"""
Stage 3 (GPU): score STITCH-S records with prompt.txt + gemma-4-31B-it.

Reuses evaluate_ray.py's prompt/compaction/scoring helpers but runs inference through
vllm_batch.run_batch (one vLLM engine per GPU) instead of the version-broken ray.data.llm.
Output: input parquet + an `evaluation` struct column (8 sub-scores + comments + total_score).
Resumable via --output (skips already-scored ids).
"""
import os, sys, json, argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_ray as E  # reuse helpers (importing is safe; only build_processor is broken)
import vllm_batch


def build_eval_messages(row, system_prompt, no_compact=False):
    target_seq_raw = E.clean_str_field(row.get("msg"))
    target_seq = target_seq_raw if no_compact else E.compact_target_sequence(target_seq_raw)
    input_data = E.clean_input_data(row.get("input"))
    input_data = E.make_json_serializable(input_data)

    user_query_zh = E.clean_str_field(row.get("user"))
    user_query_en = E.clean_str_field(input_data.get("user"))
    if user_query_zh and user_query_en and user_query_zh != user_query_en:
        user_query = {"zh_TW": user_query_zh, "en": user_query_en}
    else:
        user_query = user_query_zh or user_query_en or ""

    tools_desc = E.make_json_serializable(input_data.get("available_tools") or [])
    tool_steps = E.make_json_serializable(input_data.get("tool_steps") or [])
    ref_ans = E.clean_str_field(input_data.get("reference_answer"))
    tool_steps_c = []
    for step in tool_steps:
        if isinstance(step, dict):
            s = step.copy()
            if not no_compact:
                if "tool_call_line" in s:
                    s["tool_call_line"] = E.compact_tool_line(s["tool_call_line"])
                if "tool_result_line" in s:
                    s["tool_result_line"] = E.compact_tool_line(s["tool_result_line"])
            tool_steps_c.append(s)
        else:
            tool_steps_c.append(step)

    sample_info = {
        "user_utterance": user_query,
        "target_sequence": target_seq,
        "available_tools": tools_desc,
        "tool_steps": tool_steps_c,
        "reference_answer": ref_ans,
    }
    user_message = ("Please evaluate the following synthetic data example:\n\n```json\n"
                    + json.dumps(sample_info, ensure_ascii=False, indent=2) + "\n```")
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="eval-input parquet (id, source, user, msg, input)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--prompt", default=os.path.join(os.path.dirname(__file__), "prompt.txt"))
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--no-compact", action="store_true")
    ap.add_argument("--pass-threshold", type=int, default=12)
    args = ap.parse_args()

    system_prompt = E.load_evaluation_prompt(args.prompt)
    df = pd.read_parquet(args.input)

    done_ids = set()
    if os.path.exists(args.output):
        try:
            done_ids = set(pd.read_parquet(args.output)["id"])
        except Exception:
            done_ids = set()
    todo = df[~df["id"].isin(done_ids)].copy()
    print(f"Total {len(df)}, already scored {len(done_ids)}, to score {len(todo)}")
    if todo.empty:
        df_results = pd.read_parquet(args.output)
    else:
        msgs = [json.dumps(build_eval_messages(r, system_prompt, args.no_compact), ensure_ascii=False)
                for r in todo.to_dict("records")]
        msg_df = todo[["id"]].copy()
        msg_df["messages_json"] = msgs
        gen = vllm_batch.run_batch(
            msg_df, model=args.model, max_model_len=args.max_model_len,
            gpu_mem=args.gpu_memory_utilization, max_tokens=args.max_tokens,
            temperature=0.0, top_p=1.0, max_num_seqs=args.max_num_seqs, tag="eval",
        )
        gen.to_parquet(args.output + ".raweval.parquet")
        merged = todo.merge(gen, on="id", how="left")
        merged["generated_text"] = merged["generated_text"].fillna("")
        merged["evaluation"] = merged["generated_text"].apply(E.build_eval_struct)
        merged = merged.drop(columns=["generated_text"])
        if done_ids:
            prev = pd.read_parquet(args.output)
            merged = pd.concat([prev, merged], ignore_index=True).drop_duplicates(subset=["id"], keep="first")
        merged.to_parquet(args.output)
        df_results = merged

    # summary
    totals = df_results["evaluation"].apply(lambda x: x.get("total_score", 0) if isinstance(x, dict) else 0)
    print("\n" + "=" * 50)
    print(f"Scored: {len(df_results)}")
    print(f"Average total: {totals.mean():.2f}/16")
    print(f"Pass rate (>= {args.pass_threshold}): {(totals>=args.pass_threshold).mean()*100:.1f}%")
    cats = [("speech_first_score","Speech-first"),("tool_waiting_safety_score","ToolWaitSafe"),
            ("temporal_causality_score","TemporalCausal"),("incremental_update_score","Incremental"),
            ("stitch_markup_score","Markup"),("silence_gap_score","SilenceGap"),
            ("grounding_score","Grounding"),("naturalness_score","Naturalness")]
    for col, name in cats:
        m = df_results["evaluation"].apply(lambda x: x.get(col,0) if isinstance(x,dict) else 0).mean()
        print(f"  {name:<16}: {m:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
