# -*- coding: utf-8 -*-
"""
Shared helpers: build the generation prompt, and deterministically assemble a STITCH-S
trajectory `msg` + evaluation `input` metadata from the model's Chinese narration JSON.

Doing the markup assembly in code (not in the LLM) guarantees:
  * a speech-first opening before the first [SOPR]  (rubric #1)
  * paired/nested [SOPR]...[EOPR] and a trailing [EOR]  (rubric #5)
  * a short spoken chunk inside every tool-pending window  (rubric #6)
  * real, grounded <TOOL_CALL>/<TOOL_RESULT> straight from the source data  (rubric #4/#7)
The LLM only writes natural Traditional-Chinese spoken/reasoning text.
"""
import json

GEN_SYSTEM_HEADER = """你是一位「Agent-STITCH-S 中文語音助理合成資料」生成器。
你的工作：把一段英文 function-calling 對話，改寫成「台灣繁體中文、真人語音客服」風格的口語敘述片段。
STITCH-S 的精神：在工具還沒回來前先安全地「用講的」說話，工具結果回來後再逐步更新答覆。每個 spoken 片段都會交給 TTS 直接念出。

你只需輸出「口語敘述文字」，不要自己輸出任何標記（如 [SOPR]、<TOOL_CALL>）或 JSON 以外的東西；標記與工具內容會由程式自動組裝。

若工具屬於程式/終端機/檔案/瀏覽器操作（如 bash、執行指令、編輯檔案、查目錄、點網頁），spoken 一定要用自然口語「描述你正在做什麼」，例如「好，我先看一下專案的結構」「我來幫你跑一下測試」；reasoning 內可保留技術細節，但 spoken 與最終答覆**絕對不要逐字唸出指令、檔案路徑、程式碼、變數名或錯誤堆疊**。最終答覆要像工程師用講的對同事摘要結果，例如「我找到三個相關的設定檔，問題出在其中一個的參數設定」，而不是把路徑或程式碼唸出來。
"""

GEN_OUTPUT_SPEC = """
---
【輸出格式】只輸出一個合法 JSON 物件，不要任何 markdown 圍欄或多餘文字。結構如下：

{
  "user_zh": "把使用者需求自然翻成台灣繁體中文的口語句子（保留必要的具體實體：email、訂單號、地名、日期等，讓查詢參數仍可回溯到使用者輸入）",
  "opening": "第一句對客的安全開場 spoken（口語、與任務相關、約兩句內，例如「好的，我馬上幫您查一下，請稍等一下喔」；不可洩漏尚未查到的結果）",
  "groups": [
    {
      "reasoning": "這一批工具呼叫的內部推理（為何呼叫這些工具、要查什麼）。不會被念出，可寫得具體。",
      "waiting": "工具查詢中、結果還沒回來時，對客說的安全等待短句（口語，不可預告未知結果）"
    }
    // groups 必須剛好 N 個、依序對應每一批工具呼叫
  ],
  "final_reasoning": "所有工具結果回來後，整合結果的內部推理（不會被念出）",
  "final": "最後對客的完整答覆 spoken：自然口語、可一口氣念順、整合所有工具結果、語意與參考答案一致。數字/金額/時間/比例要寫成念得出來的口說形式（如「一千兩百元」「下午兩點」「百分之五十」）；不可出現網址、email、訂單號逐字、markdown、符號、程式碼。"
}

【硬性規則】
- groups 的數量必須剛好等於 N（見下方輸入的 group 數）。
- 全程使用台灣繁體中文（口語、自然、簡短、像真人講電話）。
- opening 與 waiting 不可講出任何尚未由工具回傳的具體結果或做出工具兌現不了的保證。
- final 必須真正用工具結果回答核心需求；若工具回傳空結果或錯誤，要誠實說明並給可行下一步。
- 不要輸出任何工具 JSON、標記、或 JSON 以外的文字。
"""


def build_gen_messages(rec):
    """rec is a row dict from gen_input.parquet. Returns chat messages for the generator."""
    tools = json.loads(rec["tools_json"]) if rec.get("tools_json") else []
    groups = json.loads(rec["groups_json"]) if rec.get("groups_json") else []
    n = len(groups)

    # describe tools compactly (name + description + params)
    tool_desc = []
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        tool_desc.append({
            "name": fn.get("name"),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {}),
        })

    # describe each group's calls + results so the model can write grounded narration
    group_view = []
    for gi, g in enumerate(groups):
        group_view.append({
            "group_index": gi,
            "tool_calls": g["calls"],
            "tool_results": g["results"],
        })

    payload = {
        "N_groups": n,
        "user_request_en": rec["user_en"],
        "reference_answer_en": rec.get("reference_answer_en", ""),
        "available_tools": tool_desc,
        "tool_call_groups": group_view,
    }
    user_msg = (
        "請把下面這段英文 function-calling 對話改寫成台灣繁體中文語音助理的 STITCH-S 敘述。\n"
        f"這次共有 {n} 批工具呼叫，groups 必須剛好 {n} 個、依序對應。\n\n"
        "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"
        + GEN_OUTPUT_SPEC
    )
    return [
        {"role": "system", "content": GEN_SYSTEM_HEADER},
        {"role": "user", "content": user_msg},
    ]


def _parse_gen_json(text):
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    # grab outermost {...}
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b == -1 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except Exception:
        return None


def _tool_call_line(call):
    return "<TOOL_CALL>" + json.dumps(
        {"name": call.get("name"), "arguments": call.get("arguments")}, ensure_ascii=False
    ) + "</TOOL_CALL>"


def _tool_result_line(response):
    return "<TOOL_RESULT>" + json.dumps(response, ensure_ascii=False) + "</TOOL_RESULT>"


def assemble(rec, raw_generated):
    """Return an eval-input record dict {id, source, user, msg, input} or None on failure.

    `rec` is the gen_input row; `raw_generated` is the LLM's JSON text.
    """
    data = _parse_gen_json(raw_generated)
    if not isinstance(data, dict):
        return None
    groups_src = json.loads(rec["groups_json"])
    n = len(groups_src)
    gen_groups = data.get("groups") or []
    opening = (data.get("opening") or "").strip()
    final = (data.get("final") or "").strip()
    user_zh = (data.get("user_zh") or "").strip()
    final_reasoning = (data.get("final_reasoning") or "").strip()
    if not opening or not final or not user_zh or len(gen_groups) != n or n == 0:
        return None

    lines = [opening]
    tool_steps = []
    for gi, (gsrc, ggen) in enumerate(zip(groups_src, gen_groups)):
        reasoning = (ggen.get("reasoning") or "").strip()
        waiting = (ggen.get("waiting") or "").strip()
        if not reasoning or not waiting:
            return None
        lines.append(f"[SOPR]{reasoning}[EOPR]")
        # all parallel calls for this group
        call_lines = [_tool_call_line(c) for c in gsrc["calls"]]
        lines.extend(call_lines)
        # spoken chunk covering the pending window
        lines.append(waiting)
        # all results for this group
        result_lines = [_tool_result_line(r) for r in gsrc["results"]]
        lines.extend(result_lines)
        # tool_steps metadata (pair each call with a result by index when possible)
        for ci, c in enumerate(gsrc["calls"]):
            res = gsrc["results"][ci] if ci < len(gsrc["results"]) else (
                gsrc["results"][0] if gsrc["results"] else None)
            tool_steps.append({
                "tool_call_line": _tool_call_line(c),
                "tool_result_line": _tool_result_line(res),
            })
    if final_reasoning:
        lines.append(f"[SOPR]{final_reasoning}[EOPR]")
    lines.append(final + "[EOR]")
    msg = "\n".join(lines)

    input_meta = {
        "user": rec["user_en"],  # English original -> evaluator treats zh+en as bilingual sample
        "available_tools": json.loads(rec["tools_json"]) if rec.get("tools_json") else [],
        "tool_steps": tool_steps,
        "reference_answer": rec.get("reference_answer_en", ""),
    }
    return {
        "id": rec["id"],
        "source": rec["source"],
        "user": user_zh,
        "msg": msg,
        "input": json.dumps(input_meta, ensure_ascii=False),
    }
