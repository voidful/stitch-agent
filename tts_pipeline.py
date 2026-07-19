# -*- coding: utf-8 -*-
"""
Shared library for synthesizing the STITCH-S spoken ("say") chunks into audio with BlueMagpie-TTS,
voiced by the hung_yi_lee speaker centroid, with the two quality controls the dataset needs:

  1. Offline best-of-N + ASR acceptance  -> catches tail-swallow / short-sentence badcases that the
     model's built-in retry_badcase (a runaway/too-long guard) does NOT catch. We generate up to
     N candidates (each with retry_badcase=True), transcribe with Whisper, and keep the lowest-CER
     take; adaptive early-exit once a take is clearly good.
  2. Per-sentence loudness alignment -> the raw model output has ~15 dB spread / 3.2 dB stdev across
     utterances, so each accepted clip is normalized to a target integrated loudness (EBU R128 LUFS),
     with an RMS fallback for clips too short to measure and a true-peak guard.
"""
import re, math
import numpy as np

# ----------------------------- segment extraction ----------------------------- #
_SOPR = re.compile(r"\[SOPR\].*?\[EOPR\]", re.DOTALL)
_TC = re.compile(r"<TOOL_CALL>.*?</TOOL_CALL>", re.DOTALL)
_TR = re.compile(r"<TOOL_RESULT>.*?</TOOL_RESULT>", re.DOTALL)

# A chunk is speech only if it has CJK, a run of >=2 latin letters, or a digit. This drops markdown
# junk that leaked into the spoken text (```/---/***, bullet rules, bare symbols) which is not
# utterable and would produce garbage audio (ASR CER ~1.0).
_HAS_SPEECH = re.compile(r"[一-鿿぀-ヿ가-힣]|[A-Za-z]{2,}|[0-9]")
_FENCE = re.compile(r"^[\s`~\-*_=#>|.•–—]+$")

def is_speechlike(s):
    return bool(s) and not _FENCE.match(s) and bool(_HAS_SPEECH.search(s))

def spoken_segments(msg):
    """Return the ordered list of spoken ('say') chunks: bare text with all non-spoken markup
    (private reasoning, tool calls, tool results, [EOR], SAY tags) removed and non-speech junk
    (markdown fences / bare symbols) filtered out."""
    m = _SOPR.sub("\n", msg)
    m = _TC.sub("\n", m)
    m = _TR.sub("\n", m)
    m = m.replace("[EOR]", "\n").replace("<SAY>", "").replace("</SAY>", "")
    return [s.strip() for s in re.split(r"\n+", m) if len(s.strip()) >= 2 and is_speechlike(s.strip())]

def extract_all_segments(ds):
    """ds -> list of dict rows {seg_id, record_id, source, seg_index, text}."""
    rows = []
    for i in range(len(ds)):
        rec = ds[i]
        rid = rec.get("id", str(i))
        src = rec.get("source", "")
        for j, seg in enumerate(spoken_segments(rec["msg"])):
            rows.append({"seg_id": f"{rid}__{j}", "record_id": rid, "source": src,
                         "seg_index": j, "text": seg})
    return rows

# --------------------------- long-text sentence split --------------------------- #
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])")

def split_long(text, max_chars=180):
    """Split an over-long spoken chunk into sentence-sized pieces for stable synthesis."""
    if len(text) <= max_chars:
        return [text]
    parts, buf = [], ""
    for piece in _SENT_SPLIT.split(text):
        if not piece:
            continue
        if len(buf) + len(piece) > max_chars and buf:
            parts.append(buf); buf = piece
        else:
            buf += piece
    if buf.strip():
        parts.append(buf)
    # any still-too-long piece: hard-wrap on commas
    out = []
    for p in parts:
        if len(p) <= max_chars:
            out.append(p); continue
        sub, b = re.split(r"(?<=[，,、])", p), ""
        for s in sub:
            if len(b) + len(s) > max_chars and b:
                out.append(b); b = s
            else:
                b += s
        if b.strip():
            out.append(b)
    return [p for p in out if p.strip()]

# ------------------------------- CER normalization ------------------------------- #
try:
    from opencc import OpenCC
    _t2s = OpenCC("t2s")
    def _to_simp(s): return _t2s.convert(s)
except Exception:
    def _to_simp(s): return s

_PUNCT = re.compile(r"[\s。，、！？；：「」『』（）()\[\]{}【】《》〈〉…—\-—.,!?;:\"'`~@#\$%\^&\*_=\+/\\|<>·]+")
_CN_NUM = {"零":"0","〇":"0","一":"1","二":"2","兩":"2","三":"3","四":"4","五":"5","六":"6",
           "七":"7","八":"8","九":"9","十":"10","百":"100","千":"1000"}

def norm_cer(text):
    """Normalize for character-error-rate comparison: to-simplified, drop punctuation/whitespace,
    lowercase latin. (Keeps digits & CJK; number word/among-digit mismatch is tolerated by the
    accept threshold since we only need to catch gross errors like a swallowed tail.)"""
    s = _to_simp(text)
    s = _PUNCT.sub("", s)
    s = s.lower()
    return s

def cer(ref, hyp):
    """Character error rate = edit_distance(ref,hyp)/len(ref) on normalized strings."""
    r, h = norm_cer(ref), norm_cer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    # Levenshtein
    import numpy as _np
    dp = _np.arange(len(h) + 1)
    for i, rc in enumerate(r, 1):
        prev = dp[0]; dp[0] = i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (rc != hc))
            prev = cur
    return dp[len(h)] / len(r)

# ------------------------------ loudness alignment ------------------------------ #
def loudness_normalize(wav, sr, target_lufs=-23.0, peak_ceiling_db=-1.0):
    """Normalize one utterance to `target_lufs` (EBU R128 integrated loudness). Falls back to RMS
    targeting for clips too short for the 400 ms LUFS block. Applies a true-peak guard so the gain
    never clips. Returns (wav_out, info)."""
    wav = np.asarray(wav, dtype=np.float32)
    info = {}
    measured = None
    try:
        import pyloudnorm as pyln
        if len(wav) >= int(0.4 * sr):
            meter = pyln.Meter(sr)
            measured = float(meter.integrated_loudness(wav))
    except Exception:
        measured = None
    if measured is not None and math.isfinite(measured):
        gain_db = target_lufs - measured
        info["mode"] = "lufs"; info["lufs_before"] = measured
    else:
        rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-9)
        rms_db = 20 * math.log10(rms)
        # -23 LUFS ~ approx -23 dBFS RMS for speech; target the RMS equivalent
        gain_db = target_lufs - rms_db
        info["mode"] = "rms"; info["rms_before_db"] = rms_db
    out = wav * (10 ** (gain_db / 20.0))
    # true-peak guard
    peak = float(np.max(np.abs(out)) + 1e-9)
    peak_db = 20 * math.log10(peak)
    if peak_db > peak_ceiling_db:
        out = out * (10 ** ((peak_ceiling_db - peak_db) / 20.0))
        info["peak_limited"] = True
    out = np.clip(out, -1.0, 1.0).astype(np.float32)
    # report resulting loudness
    try:
        import pyloudnorm as pyln
        if len(out) >= int(0.4 * sr):
            info["lufs_after"] = float(pyln.Meter(sr).integrated_loudness(out))
    except Exception:
        pass
    info["gain_db"] = gain_db
    return out, info
