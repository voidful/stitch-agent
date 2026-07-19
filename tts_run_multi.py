# -*- coding: utf-8 -*-
"""Like tts_run.py but runs WORKERS_PER_GPU workers on each GPU (memory is tiny, GPU compute has idle
gaps from CPU-bound steps + no-kernel Mamba, so packing workers fills the gaps). Shards `--segments`
into (num_gpus * workers_per_gpu) shards, one worker each, resumable + auto-restart."""
import os, sys, time, argparse, subprocess

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out", default="run_out2")
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--n-max", type=int, default=4)
    ap.add_argument("--good-cer", type=float, default=0.05)
    ap.add_argument("--accept-cer", type=float, default=0.15)
    ap.add_argument("--target-lufs", type=float, default=-23)
    ap.add_argument("--out-sr", type=int, default=24000)
    args = ap.parse_args()

    rows = open(args.segments).readlines()
    os.makedirs(args.out, exist_ok=True)
    nw = len(args.gpus) * args.workers_per_gpu
    # assign worker i -> gpu round-robin so each GPU gets exactly workers_per_gpu workers
    assign = [(i, args.gpus[i % len(args.gpus)]) for i in range(nw)]
    shard_paths, shard_n = {}, {}
    for i, _ in assign:
        sp = os.path.join(args.out, f"shard{i}.jsonl")
        with open(sp, "w") as f:
            f.writelines(rows[i::nw])
        shard_paths[i] = sp; shard_n[i] = len(rows[i::nw])
    total = len(rows)
    print(f"total {total} segs -> {nw} workers ({args.workers_per_gpu}/gpu) on {args.gpus}", flush=True)

    def meta_count(outdir):
        mp = os.path.join(outdir, "meta.jsonl")
        return sum(1 for _ in open(mp)) if os.path.exists(mp) else 0

    def launch(i, gpu, outdir):
        env = dict(os.environ)
        env.update(dict(SHARD=shard_paths[i], OUT=outdir, CUDA_VISIBLE_DEVICES=str(gpu),
                        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", N_MAX=str(args.n_max),
                        GOOD_CER=str(args.good_cer), ACCEPT_CER=str(args.accept_cer),
                        TARGET_LUFS=str(args.target_lufs), OUT_SR=str(args.out_sr)))
        lg = open(os.path.join(args.out, f"worker_w{i}_gpu{gpu}.log"), "a")
        p = subprocess.Popen([sys.executable, "tts_worker.py"], env=env, stdout=lg, stderr=lg)
        print(f"launched w{i} gpu{gpu} pid {p.pid} (shard {shard_n[i]}, done {meta_count(outdir)})", flush=True)
        return p

    procs = []
    for i, gpu in assign:
        outdir = os.path.join(args.out, f"w{i}")
        os.makedirs(outdir, exist_ok=True)
        procs.append([i, gpu, outdir, launch(i, gpu, outdir), 0])

    def done_count():
        return sum(meta_count(pr[2]) for pr in procs)

    t0 = time.time()
    while True:
        time.sleep(60)
        for pr in procs:
            i, gpu, outdir, p, r = pr
            if p.poll() is not None and meta_count(outdir) < shard_n[i] and r < 30:
                print(f"w{i} gpu{gpu} died; restart", flush=True)
                pr[3] = launch(i, gpu, outdir); pr[4] = r + 1
        n = done_count(); el = time.time() - t0
        rate = n / el if el else 0
        eta = (total - n) / rate / 3600 if rate else float("inf")
        print(f"[{el/60:.0f}min] {n}/{total} ({100*n/total:.1f}%) {rate:.2f} seg/s eta {eta:.1f}h", flush=True)
        if all(meta_count(pr[2]) >= shard_n[pr[0]] for pr in procs):
            break
    print(f"ALL DONE {done_count()}/{total} in {(time.time()-t0)/3600:.2f}h", flush=True)

if __name__ == "__main__":
    main()
