# -*- coding: utf-8 -*-
"""
One-GPU BlueMagpie-TTS synthesis worker with adaptive best-of-N + ASR acceptance + loudness align.

Reads a shard of segments (JSONL: {seg_id, record_id, source, seg_index, text}), and for each:
  * adaptive best-of-N: generate up to N_MAX candidates (retry_badcase=True), transcribe each with
    Whisper, keep the lowest-CER take, early-exit once CER <= GOOD_CER;
  * accept if best CER <= ACCEPT_CER else flag low_quality (still saved, for review);
  * loudness-normalize the accepted take to TARGET_LUFS;
  * write <out>/audio/<seg_id>.flac (optionally resampled to OUT_SR) and append a metadata row.

Env knobs: SHARD, OUT, GPU, N_MAX, GOOD_CER, ACCEPT_CER, TARGET_LUFS, OUT_SR, ASR_MODEL, LIMIT.
"""
import os, sys, json, time, math
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tts_pipeline import split_long, cer, loudness_normalize

SHARD = os.environ["SHARD"]
OUT = os.environ["OUT"]
N_MAX = int(os.environ.get("N_MAX", "4"))
GOOD_CER = float(os.environ.get("GOOD_CER", "0.05"))
ACCEPT_CER = float(os.environ.get("ACCEPT_CER", "0.15"))
TARGET_LUFS = float(os.environ.get("TARGET_LUFS", "-23"))
OUT_SR = int(os.environ.get("OUT_SR", "24000"))
ASR_MODEL = os.environ.get("ASR_MODEL", "openai/whisper-large-v3-turbo")
LIMIT = int(os.environ.get("LIMIT", "0"))
LONG_SPLIT = int(os.environ.get("LONG_SPLIT", "180"))

def log(*a): print(*a, file=sys.stderr, flush=True)

def main():
    from huggingface_hub import snapshot_download
    from bluemagpie import BlueMagpieModel
    import torchaudio.functional as AF
    from transformers import pipeline as hf_pipeline

    t0 = time.time()
    md = snapshot_download("OpenFormosa/BlueMagpie-TTS", token=True)
    model = BlueMagpieModel.from_local(md, training=False, device="cuda")
    sr = model.sample_rate
    cen = torch.load(f"{md}/checkpoints/hung_yi_lee_speaker_centroids.pt", map_location="cpu")["centroids"][0]
    asr = hf_pipeline("automatic-speech-recognition", model=ASR_MODEL, device="cuda",
                      torch_dtype=torch.float16, chunk_length_s=30)
    asr_kw = {"language": "chinese", "task": "transcribe"}
    log(f"[worker load {time.time()-t0:.0f}s] sr={sr} asr={ASR_MODEL}")

    rows = [json.loads(l) for l in open(SHARD)]
    if LIMIT:
        rows = rows[:LIMIT]
    os.makedirs(f"{OUT}/audio", exist_ok=True)
    mpath = f"{OUT}/meta.jsonl"
    done = set()
    if os.path.exists(mpath):
        for line in open(mpath):
            try:
                done.add(json.loads(line)["seg_id"])
            except Exception:
                pass
    if done:
        rows = [r for r in rows if r["seg_id"] not in done]
        log(f"[resume] {len(done)} already done; {len(rows)} remaining")
    meta_f = open(mpath, "a")

    def transcribe(wav48):
        # Whisper wants 16k mono float32
        w16 = AF.resample(torch.from_numpy(wav48).float(), sr, 16000).numpy()
        return asr({"array": w16, "sampling_rate": 16000}, generate_kwargs=asr_kw)["text"]

    def synth_one(text):
        """adaptive best-of-N over a single (already short-enough) text. returns (wav48, cer, n)."""
        best = None
        for n in range(1, N_MAX + 1):
            w = model.generate(target_text=text, speaker_centroid=cen, cfg_value=2.0,
                               inference_timesteps=10, retry_badcase=True)
            w = w.detach().cpu().float().numpy().squeeze()
            c = cer(text, transcribe(w))
            if best is None or c < best[1]:
                best = (w, c, n)
            if c <= GOOD_CER:
                break
        return best  # (wav, cer, candidates_used)

    n_done = n_accept = 0
    tstart = time.time()
    for r in rows:
        text = r["text"]
        pieces = split_long(text, LONG_SPLIT)
        wavs, cers, ncs = [], [], 0
        for p in pieces:
            w, c, n = synth_one(p)
            wavs.append(w); cers.append(c); ncs += n
        if len(wavs) == 1:
            wav = wavs[0]
        else:  # concatenate long-text pieces with 120ms silence
            gap = np.zeros(int(0.12 * sr), dtype=np.float32)
            wav = np.concatenate([x for pair in zip(wavs, [gap] * len(wavs)) for x in pair][:-1])
        seg_cer = float(max(cers))  # worst piece governs acceptance
        norm, linfo = loudness_normalize(wav, sr, target_lufs=TARGET_LUFS)
        if OUT_SR and OUT_SR != sr:
            norm = AF.resample(torch.from_numpy(norm), sr, OUT_SR).numpy()
            out_sr = OUT_SR
        else:
            out_sr = sr
        path = f"{OUT}/audio/{r['seg_id']}.flac"
        sf.write(path, norm, out_sr, format="FLAC")
        accepted = seg_cer <= ACCEPT_CER
        n_accept += int(accepted)
        meta_f.write(json.dumps({
            "seg_id": r["seg_id"], "record_id": r["record_id"], "source": r.get("source", ""),
            "seg_index": r["seg_index"], "text": text, "audio": f"audio/{r['seg_id']}.flac",
            "cer": round(seg_cer, 4), "accepted": accepted, "n_candidates": ncs,
            "n_pieces": len(pieces), "duration": round(len(norm) / out_sr, 3),
            "sr": out_sr, "lufs_after": round(linfo.get("lufs_after", float("nan")), 2),
            "loud_mode": linfo.get("mode"),
        }, ensure_ascii=False) + "\n")
        meta_f.flush()
        n_done += 1
        if n_done % 25 == 0:
            el = time.time() - tstart
            log(f"  [{n_done}/{len(rows)}] accept={n_accept} ({100*n_accept/n_done:.0f}%) "
                f"{el/n_done:.2f}s/seg eta={el/n_done*(len(rows)-n_done)/60:.0f}min")
    meta_f.close()
    log(f"[worker done] {n_done} segs, accept {n_accept} ({100*n_accept/max(n_done,1):.0f}%), "
        f"{(time.time()-tstart)/max(n_done,1):.2f}s/seg")

if __name__ == "__main__":
    main()
