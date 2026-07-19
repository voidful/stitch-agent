# -*- coding: utf-8 -*-
"""
Stage 1 (CPU): agent-sft -> STITCH-S generation input.

For each agent-sft record:
  * parse `messages` (function-calling conversation),
  * keep ONLY records with a complete tool-call chain
    (user request -> assistant tool_calls -> tool results -> final assistant answer),
  * restrict to voice-appropriate conversational sources (skip SWE / terminal / web-UI),
  * extract the first complete request->answer segment into ordered "step groups"
    (each group = one assistant tool-calling turn + its tool results),
  * emit a row carrying everything the generator needs.

The actual STITCH-S markup ([SOPR]/[EOPR]/[EOR], <TOOL_CALL>/<TOOL_RESULT>) is assembled
deterministically later (stitch_assemble.assemble_msg) from real tool data, so the LLM only
has to write natural Chinese spoken/reasoning text.
"""
import os, re, json, argparse
import pyarrow.parquet as pq
import pandas as pd
from huggingface_hub import hf_hub_download

# Conversational function-calling sources that map naturally onto a spoken voice assistant.
# SWE / terminal / browser-automation sources are excluded: a TTS voice reading bash commands or
# DOM actions cannot satisfy the STITCH-S spoken rubric and would be filtered out post-scoring,
# wasting GPU. Override with --sources to include more.
DEFAULT_SOURCES = ["toolmind", "glaive", "hermes_reasoning", "hermes", "apigen_mt", "toolace"]

# Coding / terminal / browser-automation agents. Experimental: a voice agent would NARRATE
# these actions in natural speech (the bash/DOM stays as data inside <TOOL_CALL>). Grounding
# pre-filter is skipped for these (exploring a repo means args legitimately aren't in the prompt).
CODING_SOURCES = ["nemotron_terminal", "swe_zero", "swe_rebench", "swe_smith", "swe_gym",
                  "coderforge", "at_deepseek_v4_pro", "at_synthtraces"]

MAX_RESULT_CHARS = 1800  # compact long tool-result string values to keep token size sane


def _compact(obj, max_chars=MAX_RESULT_CHARS):
    if isinstance(obj, dict):
        return {k: _compact(v, max_chars) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_compact(v, max_chars) for v in obj]
    if isinstance(obj, str) and len(obj) > max_chars:
        return obj[: max_chars - 200] + " ...[截斷]... " + obj[-150:]
    return obj


def _tool_display_names(tools):
    names = []
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        n = fn.get("name")
        if n:
            names.append(n)
    return names


def _content_to_text(c):
    """Coerce a message `content` (str | list-of-blocks | None) into a plain string."""
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for b in c:
            if isinstance(b, dict):
                parts.append(b.get("text") or b.get("content") or "")
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(p for p in parts if p)
    if isinstance(c, dict):
        return c.get("text") or c.get("content") or json.dumps(c, ensure_ascii=False)
    return str(c)


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _checkable_specific_values(arguments):
    """Yield argument values that look like SPECIFIC entities (ids, codes, emails, phones)
    whose grounding must be verifiable in text. Generic natural-language values
    (e.g. 'sports', 'beta') are skipped — the evaluator grounds those semantically."""
    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                yield from walk(x)
        elif isinstance(v, list):
            for x in v:
                yield from walk(x)
        elif isinstance(v, str):
            s = v.strip()
            if len(s) >= 4 and (
                "@" in s
                or re.search(r"\d", s)              # has a digit -> id/code/phone/date-ish
                or re.fullmatch(r"[A-Za-z]+(?:_[A-Za-z0-9]+)+", s)  # snake_case identifier
            ):
                yield s
    yield from walk(arguments)


def is_grounded(groups, user_en):
    """First-group specific entities must trace to the user utterance; later-group entities
    may also come from prior tool results. Returns False if any specific entity is ungrounded."""
    user_norm = _norm(user_en)
    prior_norm = user_norm
    for gi, g in enumerate(groups):
        for call in g["calls"]:
            for val in _checkable_specific_values(call.get("arguments")):
                vn = _norm(val)
                if not vn:
                    continue
                if vn not in prior_norm:
                    return False
        # after this group, its results become available context for later groups
        prior_norm += _norm(json.dumps(g["results"], ensure_ascii=False))
    return True


def extract_segment(messages):
    """Return (user_utterance, groups, reference_answer) for the first complete
    request->answer segment, or None if the record is not a complete tool chain.

    groups: list of {"calls": [{"name","arguments"}], "results": [response,...]}
    """
    # locate first user turn with text
    i = 0
    n = len(messages)
    while i < n and not (messages[i].get("role") == "user" and messages[i].get("content")):
        i += 1
    if i >= n:
        return None
    user_utterance = _content_to_text(messages[i]["content"])
    i += 1

    groups = []
    reference_answer = None
    while i < n:
        m = messages[i]
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", tc)
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                calls.append({"name": fn.get("name"), "arguments": args})
            # following tool turn carries the results
            results = []
            if i + 1 < n and messages[i + 1].get("role") == "tool":
                tmsg = messages[i + 1]
                tr = tmsg.get("tool_responses")
                if tr:
                    for r in tr:
                        results.append(r.get("response"))
                elif tmsg.get("content") is not None:
                    results.append(tmsg.get("content"))
                i += 2
            else:
                i += 1
            groups.append({"calls": calls, "results": results})
        elif role == "assistant" and m.get("content"):
            reference_answer = _content_to_text(m["content"])
            if not reference_answer.strip():
                i += 1
                continue
            break
        else:
            i += 1

    # completeness checks
    if not groups:
        return None
    if reference_answer is None:
        return None
    # every group must have at least one call AND at least one non-empty result
    for g in groups:
        if not g["calls"]:
            return None
        non_empty = [r for r in g["results"] if r not in (None, "", "(no output)")]
        if not non_empty:
            return None
        # number of results should plausibly cover the calls (allow >= due to batched responses)
        if len(g["results"]) < 1:
            return None
    return user_utterance, groups, reference_answer


def process_shard(path, sources, stats=None, grounding_filter=True):
    df = pq.ParquetFile(path).read_row_group(0).to_pandas()
    out = []
    for _, r in df.iterrows():
        if r["source"] not in sources:
            continue
        try:
            messages = json.loads(r["messages"])
            tools = json.loads(r["tools"]) if r["tools"] else []
        except Exception:
            continue
        seg = extract_segment(messages)
        if seg is None:
            if stats is not None:
                stats["incomplete"] += 1
            continue
        user_utterance, groups, reference_answer = seg
        # grounding pre-filter: skip records whose tool args can't be traced to the user
        # utterance (e.g. hallucinated/placeholder ids) -> saves GPU on data that would be
        # filtered out by the scorer anyway. Disabled for coding/terminal agents.
        if grounding_filter and not is_grounded(groups, user_utterance):
            if stats is not None:
                stats["ungrounded"] += 1
            continue
        # compact results inside groups
        for g in groups:
            g["results"] = [_compact(x) for x in g["results"]]
        out.append({
            "id": r["id"],
            "source": r["source"],
            "user_en": user_utterance,
            "reference_answer_en": reference_answer,
            "tools_json": json.dumps(tools, ensure_ascii=False),
            "groups_json": json.dumps(groups, ensure_ascii=False),
            "n_groups": len(groups),
            "n_calls": sum(len(g["calls"]) for g in groups),
            "tool_names": json.dumps(_tool_display_names(tools), ensure_ascii=False),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gen_input.parquet")
    ap.add_argument("--sources", default=",".join(DEFAULT_SOURCES))
    ap.add_argument("--num-shards", type=int, default=13)
    ap.add_argument("--limit", type=int, default=0, help="cap total rows (0=all); for pilots")
    ap.add_argument("--no-grounding-filter", action="store_true",
                    help="skip the grounding pre-filter (use for coding/terminal sources)")
    args = ap.parse_args()
    if args.sources.strip() == "coding":
        args.sources = ",".join(CODING_SOURCES)
    sources = set(s.strip() for s in args.sources.split(",") if s.strip())
    print("Voice-appropriate sources kept:", sorted(sources))

    all_rows = []
    per_source = {}
    stats = {"incomplete": 0, "ungrounded": 0}
    for sh in range(args.num_shards):
        p = hf_hub_download("voidful/agent-sft", f"data/shard-{sh:05d}.parquet", repo_type="dataset")
        rows = process_shard(p, sources, stats, grounding_filter=not args.no_grounding_filter)
        all_rows.extend(rows)
        for row in rows:
            per_source[row["source"]] = per_source.get(row["source"], 0) + 1
        print(f"shard{sh:02d}: kept {len(rows):6d}  (running total {len(all_rows)})")
        if args.limit and len(all_rows) >= args.limit:
            all_rows = all_rows[: args.limit]
            print(f"  reached limit {args.limit}, stopping")
            break

    out = pd.DataFrame(all_rows)
    out.to_parquet(args.out)
    print("\n=== PREFILTER SUMMARY ===")
    print(f"Skipped: incomplete-chain={stats['incomplete']}, ungrounded-args={stats['ungrounded']}")
    print(f"Total complete-chain + grounded voice records kept: {len(out)}")
    for s, c in sorted(per_source.items(), key=lambda x: -x[1]):
        print(f"  {s:18s} {c}")
    if len(out):
        print(f"avg groups/record: {out['n_groups'].mean():.2f}, avg calls/record: {out['n_calls'].mean():.2f}")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
