"""Stage 2C: Full AMBER-Generative (N=1,004, L=64, S=32, 100% Exact Uncached) on Dream-VL-7B
across 5 core decoders:
  1. dream_amber_base
  2. dream_amber_vrcd
  3. dream_amber_vigor
  4. dream_amber_vpo_0.25
  5. dream_amber_vrcd_vpo_0.25
Computes cached_full_prefix_embeds ONCE per image across all 5 decoders, writes resumable JSONL
and official AMBER JSON [{"id": 1..1004, "response": "..."}].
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
import warnings
from typing import Dict

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

warnings.filterwarnings("ignore")

from experiments.run_dreamvl_baselines import (
    dream_baseline_generate,
    install_dream_last_layer_attn_capture,
)
from experiments.run_dreamvl_chair import dream_vpo_generate, prepare_dream_inputs

MODEL_DIR = _vpo_cfg.DREAM_VL_MODEL
AMBER_PARQUET = _vpo_cfg.AMBER_GEN_PARQUET
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_dream_amber")

DREAM_AMBER_CONFIGS = {
    "dream_amber_base":          ("vpo", dict(use_what=False, gamma_what=0.0, use_when=False, gamma_when=0.0)),
    "dream_amber_vpo_0.25":      ("vpo", dict(use_what=False, gamma_what=0.0, use_when=True,  gamma_when=0.25)),
    "dream_amber_vrcd":          ("base", dict(method="vrcd", vrcd_alpha=1.5, vrcd_lam=2.0, gamma_vpo=0.0)),
    "dream_amber_vigor":         ("base", dict(method="vigor")),
    "dream_amber_vrcd_vpo_0.25": ("base", dict(method="vrcd", vrcd_alpha=1.5, vrcd_lam=2.0, gamma_vpo=0.25)),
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
    rows, seen = [], set()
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
    words, reps, d2s, times = [], [], [], []
    for r in seen.values():
        w = [x.lower() for x in re.findall(r"[A-Za-z0-9]+", r["response"])]
        words.append(len(w))
        if len(w) >= 2:
            reps.append(sum(1 for a, b in zip(w, w[1:]) if a == b) / (len(w) - 1))
            bg = list(zip(w, w[1:]))
            d2s.append(len(set(bg)) / len(bg))
        if "elapsed_s" in r:
            times.append(float(r["elapsed_s"]))
    return {
        "n_images": len(seen),
        "Avg_Words": round(float(np.mean(words)), 1) if words else 0.0,
        "Adj_Rep_pct": round(100.0 * float(np.mean(reps)), 2) if reps else 0.0,
        "Dist2_pct": round(100.0 * float(np.mean(d2s)), 1) if d2s else 0.0,
        "Avg_Time_s": round(float(np.mean(times)), 2) if times else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(DREAM_AMBER_CONFIGS.keys()))
    ap.add_argument("--n_images", type=int, default=1004)
    ap.add_argument("--gen_length", type=int, default=64)
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    tbl = pq.read_table(AMBER_PARQUET, columns=["id", "image", "query"])
    n_tot = min(args.n_images, tbl.num_rows)
    ids = tbl["id"][:n_tot].to_pylist()
    queries = tbl["query"][:n_tot].to_pylist()
    img_bytes = [x["bytes"] if isinstance(x, dict) else x for x in tbl["image"][:n_tot].to_pylist()]
    del tbl

    print("=== [STAGE 2C] Loading Dream-VL-7B ===", flush=True)
    device = "cuda:0"
    model = AutoModel.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    tokenizer = processor.tokenizer
    attn_state = install_dream_last_layer_attn_capture(model)

    out_paths = {c: os.path.join(RESULTS_DIR, f"{c}.jsonl") for c in args.configs}
    done_maps = {c: load_done_ids(out_paths[c]) for c in args.configs}
    for c in args.configs:
        print(f"2C {c}: {len(done_maps[c])}/{n_tot} done -> {out_paths[c]}", flush=True)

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
            full_pack, null_pack, mask_id, pad_id = prepare_dream_inputs(
                model, processor, img, queries[i], args.gen_length, device
            )
            pref_e, pos_i = None, None
            for c in pending:
                fam, kw = DREAM_AMBER_CONFIGS[c]
                if fam == "vpo":
                    attn_state["enabled"] = False
                    res, pref_e, pos_i = dream_vpo_generate(
                        model, tokenizer, full_pack, null_pack, mask_id, pad_id,
                        gen_length=args.gen_length, steps=args.steps,
                        mask_pad_eos=True, record_trace=False,
                        cached_full_prefix_embeds=pref_e,
                        cached_full_pos_ids=pos_i,
                        **kw,
                    )
                else:
                    res, pref_e, pos_i = dream_baseline_generate(
                        model, tokenizer, attn_state, full_pack, null_pack, mask_id, pad_id, kw,
                        gen_length=args.gen_length, steps=args.steps,
                        mask_pad_eos=True,
                        cached_full_prefix_embeds=pref_e,
                        cached_full_pos_ids=pos_i,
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
            del full_pack, null_pack, pref_e, pos_i
            torch.cuda.empty_cache()
            processed += 1
            if processed % 20 == 0 or processed == 1 or processed == total_todo:
                dt = time.time() - t0
                rate = dt / max(1, processed)
                eta = rate * (total_todo - processed)
                print(
                    f"[2C Dream-AMBER {i+1:4d}/{n_tot} | todo {processed}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()

    for c in args.configs:
        export_amber_json(out_paths[c], os.path.join(RESULTS_DIR, f"{c}.json"))
        stats = compute_fluency_stats(out_paths[c])
        print(f"[2C STATS] {c}: {json.dumps(stats)}", flush=True)
    print("STAGE 2C DONE!", flush=True)


if __name__ == "__main__":
    main()
