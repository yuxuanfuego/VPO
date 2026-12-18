"""Resumable AMBER-Generative (N=1,004) Exact Uncached runner for LLaDA-V-8B:
  - amber_base_exact:     Base (Confidence), use_fast_dllm=False
  - amber_vpo_0.25_exact: VPO (gamma=0.25),  use_fast_dllm=False

Matches Table 1 AMBER-Generative setting (gen_length=64, steps=32, block_length=64,
greedy T=0) and CHAIR-500 exact uncached bidirectional forward (use_fast_dllm=False).
Saves resumable JSONL and official AMBER JSON [{"id": 1..1004, "response": "..."}].
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from vpo import config as _vpo_cfg
import argparse
import io
import json
import os
import re
import time
from typing import Dict

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from vpo.sampler import build_prompt_embeds, load_llada_v, vpo_generate

MODEL_DIR = _vpo_cfg.LLADA_V_MODEL
AMBER_PARQUET = _vpo_cfg.AMBER_GEN_PARQUET
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_amber")

EXACT_CONFIGS = {
    "amber_base_exact": dict(
        use_what=False, gamma_what=0.0, use_when=False, gamma_when=0.0, null_mode="none"
    ),
    "amber_vpo_0.25_exact": dict(
        use_what=False, gamma_what=0.0, use_when=True, gamma_when=0.25, null_mode="drop"
    ),
}


def load_done_ids(path: str) -> Dict[int, str]:
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        done[int(r["id"])] = r["response"]
                    except Exception:
                        pass
    return done


def export_amber_json(jsonl_path: str, json_path: str):
    rows = []
    seen = set()
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                qid = int(r["id"])
                if qid not in seen:
                    seen.add(qid)
                    rows.append({"id": qid, "response": r["response"]})
    rows.sort(key=lambda x: x["id"])
    with open(json_path, "w", encoding="utf-8") as fw:
        json.dump(rows, fw, ensure_ascii=False, indent=2)


def compute_fluency_stats(jsonl_path: str) -> dict:
    seen = {}
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                seen[int(r["id"])] = r
    words_list, rep_list, d2_list, time_list = [], [], [], []
    for r in seen.values():
        w = [x.lower() for x in re.findall(r"[A-Za-z0-9]+", r["response"])]
        words_list.append(len(w))
        if len(w) >= 2:
            reps = sum(1 for a, b in zip(w, w[1:]) if a == b)
            rep_list.append(reps / (len(w) - 1))
            bg = list(zip(w, w[1:]))
            d2_list.append(len(set(bg)) / len(bg))
        if "elapsed_s" in r:
            time_list.append(float(r["elapsed_s"]))
    return {
        "n_images": len(seen),
        "Avg_Words": round(float(np.mean(words_list)), 1) if words_list else 0.0,
        "Adj_Rep_pct": round(100.0 * float(np.mean(rep_list)), 2) if rep_list else 0.0,
        "Dist2_pct": round(100.0 * float(np.mean(d2_list)), 1) if d2_list else 0.0,
        "Avg_Time_s": round(float(np.mean(time_list)), 2) if time_list else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["amber_base_exact", "amber_vpo_0.25_exact"])
    ap.add_argument("--n_images", type=int, default=1004)
    ap.add_argument("--gen_length", type=int, default=64)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--out_dir", default=RESULTS_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tbl = pq.read_table(AMBER_PARQUET, columns=["id", "image", "query"])
    n_tot = min(args.n_images, tbl.num_rows)
    ids = tbl["id"][:n_tot].to_pylist()
    queries = tbl["query"][:n_tot].to_pylist()
    img_bytes = [x["bytes"] if isinstance(x, dict) else x for x in tbl["image"][:n_tot].to_pylist()]
    del tbl

    tokenizer, model, img_proc, _ = load_llada_v(MODEL_DIR, use_fast_dllm=False)

    out_paths = {c: os.path.join(args.out_dir, f"{c}.jsonl") for c in args.configs}
    done_maps = {c: load_done_ids(out_paths[c]) for c in args.configs}
    for c in args.configs:
        assert c in EXACT_CONFIGS, f"Unknown config {c}"
        print(f"AMBER-EXACT {c}: {len(done_maps[c])}/{n_tot} done -> {out_paths[c]}", flush=True)

    fhs = {c: open(out_paths[c], "a", buffering=1) for c in args.configs}
    t0 = time.time()
    processed = 0
    total_todo = sum(1 for qid in ids if any(int(qid) not in done_maps[c] for c in args.configs))
    try:
        for i in range(n_tot):
            qid = int(ids[i])
            pending = [c for c in args.configs if qid not in done_maps[c]]
            if not pending:
                continue
            img = Image.open(io.BytesIO(img_bytes[i])).convert("RGB")
            full_e, null_e, vspan = build_prompt_embeds(model, tokenizer, img_proc, img, queries[i])
            for c in pending:
                cd = EXACT_CONFIGS[c]
                res = vpo_generate(
                    model, tokenizer, full_e, null_e, vspan,
                    gen_length=args.gen_length,
                    steps=args.steps,
                    block_length=args.gen_length,
                    use_fast_dllm=False,
                    record_trace=False,
                    **cd,
                )
                txt = res["text"].replace("\n", " ").strip()
                rec = {
                    "id": qid,
                    "config": c,
                    "response": txt,
                    "num_tokens": res.get("num_tokens", 0),
                    "elapsed_s": res.get("elapsed_s", 0.0),
                }
                fhs[c].write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_maps[c][qid] = txt
            del full_e, null_e
            torch.cuda.empty_cache()
            processed += 1
            if processed % 10 == 0 or processed == 1 or processed == total_todo:
                dt = time.time() - t0
                rate = dt / max(1, processed)
                eta = rate * (total_todo - processed)
                print(
                    f"[AMBER-EXACT {i+1:4d}/{n_tot} | todo {processed}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.2f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()

    for c in args.configs:
        export_amber_json(out_paths[c], os.path.join(args.out_dir, f"{c}.json"))
        stats = compute_fluency_stats(out_paths[c])
        print(f"[STATS] {c}: {json.dumps(stats)}", flush=True)
    print("ALL AMBER-EXACT CONFIGS DONE!", flush=True)


if __name__ == "__main__":
    main()
