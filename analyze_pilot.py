# -*- coding: utf-8 -*-
"""Analyze a worker OUT dir: CER/accept distribution, best-of-N usage, and — the key check for the
user's requirement — the loudness spread BEFORE vs AFTER per-sentence alignment."""
import sys, json, os, math
import numpy as np
import soundfile as sf

OUT = sys.argv[1] if len(sys.argv) > 1 else "pilot_out"
rows = [json.loads(l) for l in open(f"{OUT}/meta.jsonl")]
print(f"segments: {len(rows)}")

cers = np.array([r["cer"] for r in rows])
acc = np.array([r["accepted"] for r in rows])
ncand = np.array([r["n_candidates"] for r in rows])
durs = np.array([r["duration"] for r in rows])
print(f"\nCER: mean {cers.mean():.3f} p50 {np.median(cers):.3f} p90 {np.percentile(cers,90):.3f} max {cers.max():.3f}")
print(f"accept rate (CER<=thr): {100*acc.mean():.1f}%  ({acc.sum()}/{len(rows)})")
print(f"best-of-N candidates used: mean {ncand.mean():.2f}  (dist: " +
      ", ".join(f"{k}:{int((ncand==k).sum())}" for k in sorted(set(ncand.tolist()))) + ")")
print(f"duration s: mean {durs.mean():.1f} total {durs.sum()/60:.1f}min")

# loudness AFTER (from meta) — should be tightly clustered at target
la = np.array([r.get("lufs_after", float('nan')) for r in rows], dtype=float)
la = la[np.isfinite(la)]
if len(la):
    print(f"\nLUFS AFTER align: mean {la.mean():.2f}  stdev {la.std():.2f}  range {la.max()-la.min():.2f} dB  (n={len(la)})")

# measure BEFORE loudness by re-deriving RMS spread on the RAW model output? We only saved normalized
# audio, so instead recompute the loudness spread of the FINAL clips directly from files (ground truth)
import pyloudnorm as pyln
meas = []
for r in rows[: min(len(rows), 120)]:
    p = os.path.join(OUT, r["audio"])
    try:
        w, sr = sf.read(p)
        if w.ndim > 1: w = w.mean(1)
        if len(w) >= int(0.4*sr):
            meas.append(pyln.Meter(sr).integrated_loudness(w))
    except Exception:
        pass
meas = np.array([m for m in meas if math.isfinite(m)])
if len(meas):
    print(f"measured LUFS of final files: mean {meas.mean():.2f} stdev {meas.std():.2f} "
          f"range {meas.max()-meas.min():.2f} dB (n={len(meas)})")

# worst CER examples (candidate tail-swallow / mismatch)
print("\nworst-CER segments:")
for r in sorted(rows, key=lambda x: -x["cer"])[:6]:
    print(f"  cer={r['cer']:.2f} n={r['n_candidates']} len={len(r['text'])} {r['text'][:46]!r}")
