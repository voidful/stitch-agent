# -*- coding: utf-8 -*-
"""
Stage 4 (CPU): filter by quality threshold and upload to HuggingFace.

Takes the scored parquet (id, source, user, msg, input, evaluation), keeps records whose
total_score >= threshold, flattens the evaluation struct into columns, and pushes the result
to a HuggingFace dataset repo. Also writes a local copy and a small _report.json.

Requires HF_TOKEN in the environment (write access to the target repo).
"""
import os, re, json, argparse
import pandas as pd

SCORE_KEYS = [
    "speech_first_score", "tool_waiting_safety_score", "temporal_causality_score",
    "incremental_update_score", "stitch_markup_score", "silence_gap_score",
    "grounding_score", "naturalness_score",
]


def _nonempty_response(resp):
    """A tool result counts as 'real' only if it carries actual data."""
    if resp is None:
        return False
    if isinstance(resp, str):
        return resp.strip() not in ("", "(no output)", "null", "None")
    if isinstance(resp, (list, dict)):
        return len(resp) > 0
    return True


def agent_training_ready(row):
    """True only if the record is usable for agent training: a well-formed STITCH-S trajectory
    with at least one complete (tool_call -> non-empty tool_result) pair and intact markup.

    Returns (ok: bool, reason: str)."""
    msg = row.get("msg") or ""
    if not isinstance(msg, str) or not msg.strip():
        return False, "empty_msg"
    n_call = msg.count("<TOOL_CALL>")
    n_call_close = msg.count("</TOOL_CALL>")
    n_res = msg.count("<TOOL_RESULT>")
    n_res_close = msg.count("</TOOL_RESULT>")
    if n_call < 1 or n_res < 1:
        return False, "no_tool_call_or_result"
    if n_call != n_call_close or n_res != n_res_close:
        return False, "unbalanced_tool_tags"
    # STITCH-S markup integrity
    if msg.count("[SOPR]") < 1 or msg.count("[SOPR]") != msg.count("[EOPR]"):
        return False, "bad_sopr_markup"
    if "[EOR]" not in msg:
        return False, "missing_eor"

    # validate the metadata tool_steps: each step must have a parseable call + a non-empty result
    try:
        meta = json.loads(row["input"]) if isinstance(row["input"], str) else row["input"]
    except Exception:
        return False, "bad_input_json"
    steps = meta.get("tool_steps") or []
    if not steps:
        return False, "no_tool_steps"
    good_steps = 0
    for s in steps:
        call_line = s.get("tool_call_line", "")
        res_line = s.get("tool_result_line", "")
        if "<TOOL_CALL>" not in call_line or "<TOOL_RESULT>" not in res_line:
            return False, "malformed_tool_step"
        m_call = re.search(r"<TOOL_CALL>(.*)</TOOL_CALL>", call_line, re.DOTALL)
        m_res = re.search(r"<TOOL_RESULT>(.*)</TOOL_RESULT>", res_line, re.DOTALL)
        if not m_call or not m_res:
            return False, "malformed_tool_step"
        try:
            call_obj = json.loads(m_call.group(1))
            res_obj = json.loads(m_res.group(1))
        except Exception:
            return False, "tool_step_unparseable"
        if not call_obj.get("name"):
            return False, "tool_call_no_name"
        if not _nonempty_response(res_obj):
            return False, "empty_tool_result"
        good_steps += 1
    if good_steps < 1:
        return False, "no_complete_tool_step"
    # tool calls in the trajectory should each have a result available
    if n_res < n_call:
        return False, "fewer_results_than_calls"
    return True, "ok"


def flatten(df):
    ev = df["evaluation"]
    out = df.copy()
    out["total_score"] = ev.apply(lambda x: int(x.get("total_score", 0)) if isinstance(x, dict) else 0)
    for k in SCORE_KEYS:
        out[k] = ev.apply(lambda x: int(x.get(k, 0)) if isinstance(x, dict) else 0)
    # keep the full evaluation (scores + comments) as a JSON string column for transparency
    out["evaluation_json"] = ev.apply(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else "{}")
    out = out.drop(columns=["evaluation"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="scored parquet")
    ap.add_argument("--repo", default="voidful/agent-sft-stitch-zh")
    ap.add_argument("--threshold", type=int, default=12)
    ap.add_argument("--local-out", default="agent_sft_stitch_zh.parquet")
    ap.add_argument("--no-push", action="store_true", help="only write local files, do not upload")
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    flat = flatten(df)

    # gate 1: agent-training structural readiness (complete tool_call + non-empty result, valid markup)
    checks = flat.apply(lambda r: agent_training_ready(r), axis=1)
    flat["_ready"] = checks.apply(lambda t: t[0])
    flat["_reason"] = checks.apply(lambda t: t[1])
    n_unready = int((~flat["_ready"]).sum())
    reason_counts = flat.loc[~flat["_ready"], "_reason"].value_counts().to_dict()

    # gate 2: quality threshold
    passed_score = flat["total_score"] >= args.threshold
    n_below = int((flat["_ready"] & ~passed_score).sum())

    kept = flat[flat["_ready"] & passed_score].drop(columns=["_ready", "_reason"]).reset_index(drop=True)
    dropped = len(flat) - len(kept)
    print(f"Dropped {n_unready} not-agent-training-ready (reasons: {reason_counts})")
    print(f"Dropped {n_below} ready-but-below-threshold (<{args.threshold})")

    # final column order: the converted record + its scores
    cols = ["id", "source", "user", "msg", "input", "total_score"] + SCORE_KEYS + ["evaluation_json"]
    kept = kept[[c for c in cols if c in kept.columns]]

    kept.to_parquet(args.local_out)
    report = {
        "source_dataset": "voidful/agent-sft",
        "model": "google/gemma-4-31B-it",
        "scorer_prompt": "prompt.txt (8-dim / 16-pt STITCH-S rubric)",
        "threshold": args.threshold,
        "scored": int(len(flat)),
        "kept": int(len(kept)),
        "total_dropped": int(dropped),
        "dropped_not_agent_training_ready": n_unready,
        "dropped_not_ready_reasons": reason_counts,
        "dropped_below_threshold": n_below,
        "avg_total_score_kept": round(float(kept["total_score"].mean()), 3) if len(kept) else 0,
        "by_source_kept": kept["source"].value_counts().to_dict(),
    }
    with open("_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Local dataset -> {args.local_out}")

    if args.no_push:
        print("--no-push set; skipping upload.")
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("\n[ERROR] HF_TOKEN not set. Run:  ! export HF_TOKEN=hf_xxx   then re-run with same args.")
        return

    from datasets import Dataset
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="dataset", exist_ok=True)
    ds = Dataset.from_pandas(kept, preserve_index=False)
    ds.push_to_hub(args.repo, token=token)
    # attach the report as a side file
    api.upload_file(path_or_fileobj="_report.json", path_in_repo="_report.json",
                    repo_id=args.repo, repo_type="dataset")
    card = build_card(report)
    api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md",
                    repo_id=args.repo, repo_type="dataset")
    print(f"\nUploaded {len(kept)} records -> https://huggingface.co/datasets/{args.repo}")


def build_card(r):
    bs = "\n".join(f"  - {k}: {v}" for k, v in r["by_source_kept"].items())
    return f"""---
license: other
task_categories:
- text-generation
language:
- zh
tags:
- stitch-s
- speech-first
- agent
- tool-use
- tts
- zh-TW
---

# Agent-STITCH-S 中文版 (agent-sft-stitch-zh)

由 [`voidful/agent-sft`](https://huggingface.co/datasets/voidful/agent-sft) 轉換而成的**台灣繁體中文 Agent-STITCH-S 語音助理**合成資料。

## 產製流程
1. 從 `agent-sft` 篩出**具完整 tool-call 鏈**（user → tool_call → tool_result → final answer）且 **tool 參數可回溯到使用者輸入**（grounding 預過濾）的對話，並限定語音助理適用的對話式 function-calling 來源。
2. 用 **google/gemma-4-31B-it** 把每筆改寫成台灣繁體中文的 speech-first STITCH-S 軌跡：先安全開場 → `[SOPR]` 推理 → `<TOOL_CALL>` → 等待語音 → `<TOOL_RESULT>` → 逐步整合 → 最終口語答覆 `[EOR]`。標記與真實工具內容由程式確定性組裝。
3. 以 `prompt.txt`（8 維 / 16 分 STITCH-S rubric）用同一模型評分。
4. **雙重過濾**才保留：(a) **適合 agent training**——軌跡含完整且可解析的 `<TOOL_CALL>` 與**非空** `<TOOL_RESULT>` 配對、標記完整；(b) **total_score >= {r['threshold']}**。

## 欄位
- `id`, `source`：原始 agent-sft 來源
- `user`：中文使用者語句
- `msg`：STITCH-S 軌跡（含 `[SOPR]/[EOPR]/[EOR]`、`<TOOL_CALL>`、`<TOOL_RESULT>`）
- `input`：評分用 metadata（available_tools、tool_steps、reference_answer、英文原句）
- `total_score` 與 8 個分項分數、`evaluation_json`（含各維度評語）

## 統計
- 評分樣本：{r['scored']}，保留：{r['kept']}（過濾掉 {r['total_dropped']}：不適合訓練 {r['dropped_not_agent_training_ready']}、分數不足 {r['dropped_below_threshold']}）
- 保留資料平均分：{r['avg_total_score_kept']} / 16
- 各來源保留數：
{bs}
"""


if __name__ == "__main__":
    main()
