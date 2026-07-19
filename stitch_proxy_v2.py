# -*- coding: utf-8 -*-
"""
STITCH-S <-> OpenAI-tools adapter proxy, v2 (harness-tuned).

v1 pushed the model OUT OF DISTRIBUTION and suppressed tool execution:
  * it used a *paraphrase* of the training system prompt, and
  * it concatenated OpenClaw's large native-agent system scaffolding INTO the STITCH system
    identity (SYS + "[任務指示]" + <big agent prompt>), dragging the voice model off-distribution
    so it narrated actions ("我現在就存到 summary.md") instead of emitting <TOOL_CALL>.

A probe on serve_stitch2 showed the model emits write_file 6/6 when prompted with the EXACT
training system prompt, vs ~0 in the real run. v2 fixes:
  1. SYS = the EXACT training STITCH_SYS (prepare_sft_data.py) + an explicit action rule.
  2. tools folded into the SAME system message in the training format ("可用工具：\n"+json).
  3. OpenClaw's generic agent system prompt is NOT merged into the STITCH identity; the task itself
     already arrives in the user turn (PinchBench), so we keep only a short compressed hint (or drop).
Everything else (trajectory reconstruction, stop at <TOOL_RESULT>, TOOL_CALL->tool_calls) is
unchanged from v1 -- that part was proven correct by the probe.

Env: PROXY_UPSTREAM, PROXY_MODEL_ID, PROXY_PORT, PROXY_DROP_OC_SYSTEM (default "1"), PROXY_DEBUG.
"""
import os, re, json, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("PROXY_UPSTREAM", "http://127.0.0.1:8010/v1")
MODEL_ID = os.environ.get("PROXY_MODEL_ID", "google/gemma-4-E4B-it")
PORT = int(os.environ.get("PROXY_PORT", "8000"))
DROP_OC_SYSTEM = os.environ.get("PROXY_DROP_OC_SYSTEM", "1") == "1"
DEBUG = os.environ.get("PROXY_DEBUG", "0") == "1"

# EXACT training system prompt (must match prepare_sft_data.py STITCH_SYS) so the model stays
# in-distribution.
STITCH_SYS = (
    "你是一位台灣繁體中文語音助理，採用 STITCH-S speech-first 策略：在工具結果回來之前，先用安全、口語的話回應使用者；"
    "工具結果回來後再逐步更新答覆。每個 spoken 片段都會被 TTS 直接念出，必須口語自然、簡短，不可念出指令、路徑、網址、email、程式碼、訂單號或符號，"
    "數字與時間要用念得出來的口說形式。\n"
    "格式：用 [SOPR] 與 [EOPR] 包住不會被念出的內部推理；用 <TOOL_CALL>{\"name\":...,\"arguments\":{...}}</TOOL_CALL> 呼叫工具；"
    "工具回傳會以 <TOOL_RESULT>{...}</TOOL_RESULT> 提供；全部完成後用 [EOR] 結束。第一個 [SOPR] 之前必須先有一句對客的安全開場 spoken。"
)
# Explicit "narrating != doing" rule -- keeps the voice model from claiming completion without acting.
ACT_RULE = (
    "\n重要：任何會改變或產生檔案的動作（存檔、寫檔、建立/修改檔案、執行指令）都必須實際輸出對應的 "
    "<TOOL_CALL>，光用口語說「已存檔／我來存」不算完成，系統不會替你執行。任務要求輸出檔案時，務必先呼叫寫檔工具，"
    "收到成功的 <TOOL_RESULT> 後再用一句口語確認並輸出 [EOR]。"
)

TOOL_CALL_RE = re.compile(r"<TOOL_CALL>\s*(\{.*?\})\s*</TOOL_CALL>", re.DOTALL)
SOPR_RE = re.compile(r"\[SOPR\].*?\[EOPR\]", re.DOTALL)
SAY_RE = re.compile(r"</?SAY>")
# A "holding/promise" opening the speech-first model emits before acting (稍等/馬上/我來…). We only
# drive continuation for these -- NOT for substantive final answers -- so single-call tasks that end
# with a spoken answer (stock price, calendar confirmation) are left alone.
HOLD_RE = re.compile(r"(稍等|稍候|等我|馬上|立刻|接下來|我會|我來|我先|讓我|現在就|這就|幫(你|您).{0,8}(整理|處理|查|找|看|存|寫|建立|準備|規劃|分類|安排)|請(你|您)?稍|一下(喔|唷|囉|哦)?[。！!]?$)")


def _looks_like_hold(text):
    """True if `text` reads as a pre-action holding line (short + promise language, no real answer)."""
    stripped = _clean_spoken(text)
    return len(stripped) <= 160 and bool(HOLD_RE.search(stripped))


def _tools_block(tools):
    out = []
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        out.append({"name": fn.get("name"), "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {})})
    return out


def _tool_call_line(name, arguments):
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except Exception:
            pass
    return "<TOOL_CALL>" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "</TOOL_CALL>"


def _clean_spoken(text):
    text = SOPR_RE.sub("", text)
    text = TOOL_CALL_RE.sub("", text)
    text = SAY_RE.sub("", text)
    text = text.replace("[EOR]", "").replace("[SOPR]", "").replace("[EOPR]", "")
    return text.strip()


def _content_to_text(content):
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return content or ""


def build_upstream_messages(messages, tools):
    """Translate OpenClaw's OpenAI messages into a continued STITCH-S chat for vLLM.

    The STITCH system message = exact training prompt + action rule + tools (training format).
    OpenClaw's own system scaffolding is dropped by default (task text comes in the user turn);
    if kept, it goes in as a short compressed hint so it can't dominate the STITCH identity."""
    sys_extra = []
    convo = []
    for m in messages:
        if m.get("role") == "system":
            c = _content_to_text(m.get("content"))
            if c:
                sys_extra.append(c)
        else:
            convo.append(m)

    sys_text = STITCH_SYS + ACT_RULE + "\n\n可用工具：\n" + json.dumps(_tools_block(tools), ensure_ascii=False)
    if sys_extra and not DROP_OC_SYSTEM:
        hint = " ".join(sys_extra)
        sys_text += "\n\n[任務背景（僅供參考，實際指令以使用者訊息為準）]\n" + hint[:1200]

    traj = []
    first_user_content = None
    for m in convo:
        role = m.get("role")
        content = _content_to_text(m.get("content"))
        if role == "user":
            if first_user_content is None:
                first_user_content = content
            else:
                traj.append("\n[使用者又說]" + content)
        elif role == "assistant":
            if content.strip():
                traj.append(content.strip())
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function", {})
                traj.append(_tool_call_line(fn.get("name"), fn.get("arguments")))
        elif role == "tool":
            tc = m.get("content")
            traj.append("<TOOL_RESULT>" + (tc if isinstance(tc, str) else json.dumps(tc, ensure_ascii=False)) + "</TOOL_RESULT>")

    out_msgs = [{"role": "system", "content": sys_text},
                {"role": "user", "content": first_user_content or ""}]
    if traj:
        out_msgs.append({"role": "assistant", "content": "\n".join(traj)})
        return out_msgs, True
    return out_msgs, False


def call_upstream(messages, continue_final, max_tokens, temperature):
    body = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens or 1024,
        "temperature": temperature if temperature is not None else 0.3,
        "stop": ["<TOOL_RESULT>", "<end_of_turn>"],
    }
    if continue_final:
        body["add_generation_prompt"] = False
        body["continue_final_message"] = True
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(UPSTREAM.rstrip("/") + "/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def parse_output(text):
    tool_calls = []
    for i, mtc in enumerate(TOOL_CALL_RE.finditer(text)):
        try:
            obj = json.loads(mtc.group(1))
        except Exception:
            continue
        if "function" in obj and isinstance(obj["function"], dict):
            obj = obj["function"]
        name = obj.get("name")
        args = obj.get("arguments", {})
        if not name:
            continue
        tool_calls.append({
            "id": f"call_{i}_{int(time.time()*1000)%100000}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False) if not isinstance(args, str) else args},
        })
    if tool_calls:
        first = TOOL_CALL_RE.search(text)
        content = _clean_spoken(text[: first.start()]) if first else _clean_spoken(text)
    else:
        content = _clean_spoken(text)
    return content, tool_calls


class Handler(BaseHTTPRequestHandler):
    _dumped = False

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "stitch-proxy"}]})
        else:
            self._send(200, {"status": "ok"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            req = json.loads(raw)
        except Exception:
            self._send(400, {"error": "bad json"}); return
        try:
            messages = req.get("messages", [])
            tools = req.get("tools", [])
            up_msgs, cont = build_upstream_messages(messages, tools)
            if DEBUG and not Handler._dumped:
                Handler._dumped = True
                with open("/tmp/proxy_v2_debug.json", "w") as f:
                    json.dump({"up_msgs": up_msgs, "continue_final": cont}, f, ensure_ascii=False, indent=2)
            mt, tp = req.get("max_tokens"), req.get("temperature")
            resp = call_upstream(up_msgs, cont, mt, tp)
            text = resp["choices"][0]["message"].get("content") or ""
            # Drive the turn to completion: the speech-first model often emits only a holding opening
            # ("馬上幫您…請稍等") and ends the turn before acting. In training the opening is followed
            # by the tool call in the SAME turn, so if there's no <TOOL_CALL> and no [EOR] yet, continue
            # generating (continue_final from the accumulated text). Bounded to avoid loops.
            tries = 0
            while (tries < 2 and not TOOL_CALL_RE.search(text) and "[EOR]" not in text
                   and text.strip() and _looks_like_hold(text)):
                tries += 1
                cont_msgs = [m for m in up_msgs]
                if cont_msgs and cont_msgs[-1]["role"] == "assistant":
                    cont_msgs = cont_msgs[:-1] + [{"role": "assistant",
                                                    "content": cont_msgs[-1]["content"] + "\n" + text}]
                else:
                    cont_msgs = cont_msgs + [{"role": "assistant", "content": text}]
                resp = call_upstream(cont_msgs, True, mt, tp)
                more = resp["choices"][0]["message"].get("content") or ""
                if not more.strip():
                    break
                text = text + "\n" + more
            content, tool_calls = parse_output(text)
            msg = {"role": "assistant", "content": content if content else None}
            finish = "stop"
            if tool_calls:
                msg["tool_calls"] = tool_calls
                finish = "tool_calls"
            out = {
                "id": resp.get("id", "chatcmpl-proxy"),
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": resp.get("usage", {}),
            }
            self._send(200, out)
        except urllib.error.HTTPError as e:
            self._send(502, {"error": f"upstream {e.code}: {e.read()[:300].decode('utf-8','ignore')}"})
        except Exception as e:
            self._send(500, {"error": repr(e)[:300]})


if __name__ == "__main__":
    print(f"STITCH proxy v2 on :{PORT} -> {UPSTREAM} (model {MODEL_ID}, drop_oc_system={DROP_OC_SYSTEM})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
