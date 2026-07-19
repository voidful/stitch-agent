# -*- coding: utf-8 -*-
"""
Data-parallel vLLM batch runner that bypasses the (version-broken) ray.data.llm stage.

run_batch(df, ...) splits `df` (columns: id, messages_json) across all visible GPUs, launches
one vllm_worker.py subprocess per GPU (each pinned via CUDA_VISIBLE_DEVICES), waits, and
concatenates the per-GPU outputs into a single {id, generated_text} DataFrame.

Each GPU runs an independent vLLM engine -> full data-parallel GPU utilization.
"""
import os, sys, time, subprocess, tempfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "vllm_worker.py")


def _num_gpus():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 1


def run_batch(df, model="google/gemma-4-31B-it", max_model_len=12288, gpu_mem=0.90,
              max_tokens=1200, temperature=0.6, top_p=0.9, max_num_seqs=256,
              n_gpus=None, workdir=None, tag="batch"):
    """df must have columns 'id' and 'messages_json'. Returns df[id, generated_text]."""
    assert "id" in df.columns and "messages_json" in df.columns
    n_gpus = n_gpus or _num_gpus()
    n_gpus = max(1, min(n_gpus, len(df))) if len(df) else 1
    workdir = workdir or tempfile.mkdtemp(prefix=f"vllm_{tag}_")
    os.makedirs(workdir, exist_ok=True)

    # split into n_gpus contiguous shards
    shards = []
    idxs = list(range(len(df)))
    chunk = (len(df) + n_gpus - 1) // n_gpus
    for g in range(n_gpus):
        part = df.iloc[g * chunk:(g + 1) * chunk]
        if part.empty:
            continue
        ip = os.path.join(workdir, f"in_{g}.parquet")
        op = os.path.join(workdir, f"out_{g}.parquet")
        part[["id", "messages_json"]].to_parquet(ip)
        shards.append((g, ip, op))

    procs = []
    for g, ip, op in shards:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        env["VLLM_USE_V1"] = env.get("VLLM_USE_V1", "1")
        env["TOKENIZERS_PARALLELISM"] = "false"
        logf = open(os.path.join(workdir, f"worker_{g}.log"), "w")
        cmd = [sys.executable, WORKER, "--in", ip, "--out", op, "--model", model,
               "--max-model-len", str(max_model_len), "--gpu-memory-utilization", str(gpu_mem),
               "--max-tokens", str(max_tokens), "--temperature", str(temperature),
               "--top-p", str(top_p), "--max-num-seqs", str(max_num_seqs)]
        print(f"[launch] gpu {g}: {len(part) if False else ''} -> {op}")
        procs.append((g, subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT), op, logf))

    t0 = time.time()
    results = []
    failed = []
    for g, p, op, logf in procs:
        rc = p.wait()
        logf.close()
        if rc != 0:
            failed.append((g, op))
            print(f"[worker gpu {g}] FAILED rc={rc}; see {workdir}/worker_{g}.log")
            continue
        if os.path.exists(op):
            results.append(pd.read_parquet(op))
    if failed:
        # surface the tail of the first failed worker log to aid debugging
        g0, _ = failed[0]
        try:
            with open(os.path.join(workdir, f"worker_{g0}.log")) as f:
                tail = "".join(f.readlines()[-25:])
            print(f"\n=== worker {g0} log tail ===\n{tail}")
        except Exception:
            pass
        if not results:
            raise RuntimeError(f"All vLLM workers failed. workdir={workdir}")
    out = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=["id", "generated_text"])
    print(f"[run_batch:{tag}] {len(out)} generations across {len(shards)} GPU(s) in {time.time()-t0:.1f}s")
    return out
