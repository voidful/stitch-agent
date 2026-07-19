# -*- coding: utf-8 -*-
"""
Multi-GPU launcher for the BlueMagpie TTS synthesis. Shards a segments JSONL round-robin across GPUs,
launches one tts_worker.py per GPU, and monitors aggregate progress. Resumable: workers skip seg_ids
already present in their meta.jsonl, so re-running continues where it stopped.

Usage:
  python tts_run.py --segments segments_all.jsonl --out run_out --gpus 0 1 2 3 \
      [--n-max 4 --good-cer 0.05 --accept-cer 0.15 --target-lufs -23 --out-sr 24000 --limit 0]
"""
import os, sys, json, time, argparse, subprocess, signal

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out", default="run_out")
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--n-max", type=int, default=4)
    ap.add_argument("--good-cer", type=float, default=0.05)
    ap.add_argument("--accept-cer", type=float, default=0.15)
    ap.add_argument("--target-lufs", type=float, default=-23)
    ap.add_argument("--out-sr", type=int, default=24000)
    ap.add_argument("--limit", type=int, default=0, help="cap total segments (debug)")
    args = ap.parse_args()

    rows = [l for l in open(args.segments)]
    if args.limit:
        rows = rows[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    ng = len(args.gpus)
    shard_paths = []
    for k in range(ng):
        sp = os.path.join(args.out, f"shard{k}.jsonl")
        with open(sp, "w") as f:
            f.writelines(rows[k::ng])
        shard_paths.append(sp)
    total = len(rows)
    print(f"total {total} segs -> {ng} shards (~{total//ng} each) on GPUs {args.gpus}", flush=True)

    shard_n = {k: sum(1 for _ in open(shard_paths[k])) for k in range(ng)}

    def meta_count(outdir):
        mp = os.path.join(outdir, "meta.jsonl")
        return sum(1 for _ in open(mp)) if os.path.exists(mp) else 0

    def launch(k, gpu, outdir):
        env = dict(os.environ)
        env.update(dict(
            SHARD=shard_paths[k], OUT=outdir, GPU=str(gpu),
            CUDA_VISIBLE_DEVICES=str(gpu), N_MAX=str(args.n_max),
            GOOD_CER=str(args.good_cer), ACCEPT_CER=str(args.accept_cer),
            TARGET_LUFS=str(args.target_lufs), OUT_SR=str(args.out_sr),
        ))
        lg = open(os.path.join(args.out, f"worker_gpu{gpu}.log"), "a")
        p = subprocess.Popen([sys.executable, "tts_worker.py"], env=env, stdout=lg, stderr=lg)
        print(f"launched worker gpu{gpu} pid {p.pid} (shard {shard_n[k]}, done {meta_count(outdir)})", flush=True)
        return p

    procs = []  # (k, gpu, outdir, proc, restarts)
    for k, gpu in enumerate(args.gpus):
        outdir = os.path.join(args.out, f"gpu{gpu}")
        os.makedirs(outdir, exist_ok=True)
        procs.append([k, gpu, outdir, launch(k, gpu, outdir), 0])

    def done_count():
        return sum(meta_count(pr[2]) for pr in procs)

    t0 = time.time()
    while True:
        time.sleep(60)
        alive = 0
        for pr in procs:
            k, gpu, outdir, p, restarts = pr
            if p.poll() is None:
                alive += 1
                continue
            # worker exited: relaunch (resume) if its shard isn't complete and we haven't given up
            if meta_count(outdir) < shard_n[k] and restarts < 20:
                print(f"worker gpu{gpu} died (exit {p.returncode}) at {meta_count(outdir)}/{shard_n[k]}; restarting", flush=True)
                pr[3] = launch(k, gpu, outdir); pr[4] = restarts + 1; alive += 1
        n = done_count(); el = time.time() - t0
        rate = n / el if el > 0 else 0
        eta = (total - n) / rate / 3600 if rate > 0 else float("inf")
        print(f"[{el/60:.0f}min] {n}/{total} ({100*n/total:.1f}%) {rate:.2f} seg/s eta {eta:.1f}h alive={alive}", flush=True)
        if all(meta_count(pr[2]) >= shard_n[pr[0]] for pr in procs):
            break
    print(f"ALL DONE {done_count()}/{total} in {(time.time()-t0)/3600:.2f}h", flush=True)

if __name__ == "__main__":
    main()
