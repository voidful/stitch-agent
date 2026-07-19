# -*- coding: utf-8 -*-
"""
STITCH-S <-> OpenAI-tools adapter proxy.

OpenClaw drives agents with native OpenAI function-calling (sends `tools`, expects `tool_calls`).
Our finetuned E4B models instead emit STITCH-S markup (`<SAY>`/spoken, `[SOPR]..[EOPR]` reasoning,
`<TOOL_CALL>{...}</TOOL_CALL>`, `<TOOL_RESULT>{...}</TOOL_RESULT>`, `[EOR]`). This proxy bridges them:

  OpenClaw  --(OpenAI chat + tools)-->  THIS PROXY  --(plain chat, no tools)-->  vLLM (model)
            <--(content + tool_calls)---              <--(STITCH-S text)--------

Per request it:
  * folds OpenClaw's `tools` into the STITCH-S system prompt (so vLLM never sees `tools` -> no 400),
  * rebuilds the prior turns into one continued STITCH-S assistant trajectory (tool results become
    <TOOL_RESULT> blocks), and makes vLLM continue it,
  * stops generation right before a hallucinated <TOOL_RESULT> (so the real tool runs in OpenClaw),
  * parses emitted <TOOL_CALL> markup into OpenAI `tool_calls`, strips reasoning, returns spoken text.

Stdlib only (http.server + urllib) so it needs no extra deps.
"""
import os, re, json, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("PROXY_UPSTREAM", "http://127.0.0.1:8010/v1")
MODEL_ID = os.environ.get("PROXY_MODEL_ID", "google/gemma-4-E4B-it")
PORT = int(os.environ.get("PROXY_PORT", "8000"))

SYS = (
    "你是一位台灣繁體中文語音助理，採用 STITCH-S speech-first 策略：先用安全口語回應，"
    "需要用工具時就呼叫工具，工具結果回來後再逐步更新答覆。"
    "用 [SOPR]…[EOPR] 包住不會念出的內部推理；需要呼叫工具時輸出一行 "
    "<TOOL_CALL>{\"name\": 工具名, \"arguments\": {參數}}</TOOL_CALL>；"
    "工具回傳會以 <TOOL_RESULT>{...}</TOOL_RESULT> 提供；全部完成後輸出 [EOR]。"
    "只在需要時呼叫工具；能直接回答就直接回答並輸出 [EOR]。"
)

TOOL_CALL_RE = re.compile(r"<TOOL_CALL>\s*(\{.*?\})\s*</TOOL_CALL>", re.DOTALL)
SOPR_RE = re.compile(r"\[SOPR\].*?\[EOPR\]", re.DOTALL)
SAY_RE = re.compile(r"</?SAY>")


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


def build_upstream_messages(messages):
    """Translate OpenClaw's OpenAI messages into a continued STITCH-S chat for vLLM.

    Returns (messages, continue_final) where continue_final asks vLLM to keep writing the last
    assistant turn (used once we have tool results to fold back in)."""
    tools = []
    sys_extra = []
    user_first = None
    # gather system text + tools + first user
    convo = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
            if c:
                sys_extra.append(c)
        else:
            convo.append(m)
    # tools come in on the request, injected separately (see handle)

    sys_text = SYS
    if sys_extra:
        sys_text += "\n\n[任務指示]\n" + "\n".join(sys_extra)

    # Build the assistant trajectory from convo turns after the first user message.
    traj = []
    first_user_content = None
    for m in convo:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        content = content or ""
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
            tc = content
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
    """Return (content, tool_calls) in OpenAI shape."""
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
        # keep only the speech-first opening before the first tool call; drop any hallucinated
        # waiting/result/answer the model wrote past it (the real tool runs in OpenClaw).
        first = TOOL_CALL_RE.search(text)
        content = _clean_spoken(text[: first.start()]) if first else _clean_spoken(text)
    else:
        content = _clean_spoken(text)
    return content, tool_calls


class Handler(BaseHTTPRequestHandler):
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
            # inject tools into system prompt
            if tools:
                messages = [{"role": "system", "content": "可用工具：\n" + json.dumps(_tools_block(tools), ensure_ascii=False)}] + messages
            up_msgs, cont = build_upstream_messages(messages)
            resp = call_upstream(up_msgs, cont, req.get("max_tokens"), req.get("temperature"))
            text = resp["choices"][0]["message"].get("content") or ""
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
    print(f"STITCH proxy on :{PORT} -> {UPSTREAM} (model {MODEL_ID})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
