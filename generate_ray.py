# -*- coding: utf-8 -*-
"""
Stage 2 (GPU): generate Chinese STITCH-S narration with gemma-4-31B-it via Ray Data + vLLM.

Pure data-parallel: one vLLM replica per GPU (concurrency 0 -> auto = #GPUs). The model only
writes natural Traditional-Chinese spoken/reasoning text as JSON; the STITCH-S markup and the
real <TOOL_CALL>/<TOOL_RESULT> are assembled deterministically in the driver (stitch_assemble).
Output is an eval-input parquet (id, source, user, msg, input) consumed by evaluate_ray.py.
"""
import os, sys, json, argparse, time
import pandas as pd
import ray
from ray.data.llm import vLLMEngineProcessorConfig, build_processor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitch_assemble  # noqa: E402  (driver-side assembly only)

MAX_OUTPUT_TOKENS = 1200
TEMPERATURE = 0.6
TOP_P = 0.9

# Prompt building is INLINED here (not imported) so it is self-contained when
# Ray cloudpickles preprocess_gen into worker processes.
GEN_SYSTEM_HEADER = stitch_assemble.GEN_SYSTEM_HEADER
GEN_OUTPUT_SPEC = stitch_assemble.GEN_OUTPUT_SPEC


def _build_gen_messages(row):
    tools = json.loads(row["tools_json"]) if row.get("tools_json") else []
    groups = json.loads(row["groups_json"]) if row.get("groups_json") else []
    n = len(groups)
    tool_desc = []
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        tool_desc.append({"name": fn.get("name"), "description": fn.get("description", ""),
                          "parameters": fn.get("parameters", {})})
    group_view = [{"group_index": gi, "tool_calls": g["calls"], "tool_results": g["results"]}
                  for gi, g in enumerate(groups)]
    payload = {"N_groups": n, "user_request_en": row["user_en"],
               "reference_answer_en": row.get("reference_answer_en", ""),
               "available_tools": tool_desc, "tool_call_groups": group_view}
    user_msg = (
        "請把下面這段英文 function-calling 對話改寫成台灣繁體中文語音助理的 STITCH-S 敘述。\n"
        f"這次共有 {n} 批工具呼叫，groups 必須剛好 {n} 個、依序對應。\n\n"
        "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```" + GEN_OUTPUT_SPEC
    )
    return [{"role": "system", "content": GEN_SYSTEM_HEADER},
            {"role": "user", "content": user_msg}]


def preprocess_gen(row):
    messages = _build_gen_messages(row)
    return {
        "id": row["id"],
        "messages": messages,
        "sampling_params": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_OUTPUT_TOKENS,
        },
    }


def postprocess_gen(row):
    return {"id": row["id"], "raw_response": row.get("generated_text") or row.get("response") or ""}


def main():
    global MAX_OUTPUT_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="gen_input.parquet")
    ap.add_argument("--output", default="gen_output.parquet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=MAX_OUTPUT_TOKENS)
    ap.add_argument("--gpus-per-node", type=int, default=4)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--concurrency", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-concurrent-batches", type=int, default=8)
    ap.add_argument("--kv-cache-dtype", default="auto")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=32768)
    args = ap.parse_args()
    MAX_OUTPUT_TOKENS = args.max_tokens

    df = pd.read_parquet(args.input)
    if args.limit and args.limit < len(df):
        df = df.head(args.limit).copy()
    print(f"Loaded {len(df)} records to generate.")

    ray.init(address=os.environ.get("RAY_ADDRESS", "auto") if os.environ.get("RAY_ADDRESS") else None)
    cluster_gpus = int(ray.cluster_resources().get("GPU", 0)) or args.gpus_per_node
    num_replicas = args.concurrency if args.concurrency > 0 else max(1, cluster_gpus)
    print(f"[Cluster] GPUs={cluster_gpus}, vLLM replicas={num_replicas}")

    ds = ray.data.from_pandas(df)

    engine_kwargs = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "max_model_len": args.max_model_len,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,  # shared gen system prompt -> high hit rate
        "kv_cache_dtype": args.kv_cache_dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "trust_remote_code": True,
    }
    config = vLLMEngineProcessorConfig(
        model_source=args.model,
        engine_kwargs=engine_kwargs,
        concurrency=(num_replicas, num_replicas),
        batch_size=args.batch_size,
        should_continue_on_error=True,
        max_concurrent_batches=args.max_concurrent_batches,
        experimental={"max_tasks_in_flight_per_actor": 16},
    )
    processor = build_processor(config, preprocess=preprocess_gen, postprocess=postprocess_gen)

    print("Running generation...")
    t0 = time.time()
    out_ds = processor(ds)
    out_df = pd.DataFrame(out_ds.take_all())
    print(f"Generation done in {time.time()-t0:.1f}s. Got {len(out_df)} rows. cols={list(out_df.columns)}")

    if out_df.empty:
        out_df = pd.DataFrame(columns=["id", "raw_response"])
    # normalize the generated-text column name across ray.data.llm versions
    if "raw_response" not in out_df.columns:
        for cand in ("generated_text", "response", "text", "output"):
            if cand in out_df.columns:
                out_df["raw_response"] = out_df[cand]
                break
        else:
            out_df["raw_response"] = ""
    if "id" not in out_df.columns:
        raise RuntimeError(f"processor output missing id; cols={list(out_df.columns)}")
    # checkpoint raw generations so we never lose GPU work to a downstream bug
    out_df[["id", "raw_response"]].to_parquet(args.output + ".rawgen.parquet")
    out_df = out_df[["id", "raw_response"]].drop_duplicates(subset=["id"], keep="first")
    merged = df.merge(out_df, on="id", how="left")
    merged["raw_response"] = merged["raw_response"].fillna("")

    # driver-side deterministic assembly
    records = []
    n_fail = 0
    for _, rec in merged.iterrows():
        asm = stitch_assemble.assemble(rec.to_dict(), rec["raw_response"])
        if asm is None:
            n_fail += 1
            continue
        records.append(asm)
    eval_df = pd.DataFrame(records)
    eval_df.to_parquet(args.output)
    print(f"Assembled {len(eval_df)} STITCH-S records ({n_fail} unparseable/invalid, dropped).")
    print(f"Saved eval-input -> {args.output}")


if __name__ == "__main__":
    main()
