"""Resumable AMBER-Generative (N=1,004) runner for LLaDA-V-8B covering ALL 11 Fast-dLLM decoders
from Table 1:
  Base, WHAT (0.5), AAR, VISAGE, VIG-Sampler, StepRefine, VRCD, VIGOR,
  VRCD+VPO (0.25), VPO (0.25), VPO (0.35).

Matches official VIGOR AMBER-Generative setting (gen_length=64, steps=32, block_length=64,
greedy T=0, prompt="Describe this image.") and saves both resumable JSONL and official
AMBER JSON format [{"id": 1..1004, "response": "..."}] for junyangwang0410/AMBER/inference.py.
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
import time
from typing import Dict

import pyarrow.parquet as pq
import torch
from PIL import Image

from experiments.run_lladav_baselines import baseline_generate, install_last_layer_attn_capture
from experiments.run_lladav_baselines_2026 import new_baseline_generate
from vpo.sampler import build_prompt_embeds, load_llada_v, vpo_generate

MODEL_DIR = _vpo_cfg.LLADA_V_MODEL
AMBER_PARQUET = _vpo_cfg.AMBER_GEN_PARQUET
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_amber")

AMBER_CONFIGS = {
    "amber_base":          ("vpo", dict(use_what=False, gamma_what=0.0, use_when=False, gamma_when=0.0, null_mode="none")),
    "amber_what_0.5":      ("vpo", dict(use_what=True,  gamma_what=0.5, use_when=False, gamma_when=0.0, null_mode="drop")),
    "amber_vpo_0.25":      ("vpo", dict(use_what=False, gamma_what=0.0, use_when=True,  gamma_when=0.25, null_mode="drop")),
    "amber_vpo_0.35":      ("vpo", dict(use_what=False, gamma_what=0.0, use_when=True,  gamma_when=0.35, null_mode="drop")),
    "amber_aar":           ("base", dict(method="aar",  gamma_when=0.0,  vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4)),
    "amber_vrcd":          ("base", dict(method="vrcd", gamma_when=0.0,  vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4)),
    "amber_vrcd_vpo_0.25": ("base", dict(method="vrcd", gamma_when=0.25, vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4)),
    "amber_visage":        ("new",  dict(method="visage",      visage_alpha=0.5, visage_beta=0.25, visage_delta=1e-6)),
    "amber_vig_sampler":   ("new",  dict(method="vig_sampler", vig_gamma=1.0, vig_lam=3.0)),
    "amber_steprefine":    ("new",  dict(method="steprefine",  sr_window=16, sr_k=1.5)),
    "amber_vigor":         ("new",  dict(method="vigor")),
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


def run_one(model, tokenizer, attn_state, full_e, null_e, vspan, cfg_name, gen_length, steps, prefix_refresh):
    family, cd = AMBER_CONFIGS[cfg_name]
    if family == "vpo":
        attn_state["enabled"] = False
        return vpo_generate(
            model, tokenizer, full_e, null_e, vspan,
            gen_length=gen_length, steps=steps, block_length=gen_length,
            use_fast_dllm=True, prefix_refresh_interval=prefix_refresh,
            record_trace=False, **cd,
        )
    elif family == "base":
        return baseline_generate(
            model, tokenizer, attn_state, full_e, null_e, vspan,
            gen_length=gen_length, steps=steps, block_length=gen_length,
            use_fast_dllm=True, prefix_refresh_interval=prefix_refresh,
            **cd,
        )
    elif family == "new":
        return new_baseline_generate(
            model, tokenizer, attn_state, full_e, vspan, cd,
            gen_length=gen_length, steps=steps, block_length=gen_length,
            use_fast_dllm=True, prefix_refresh_interval=prefix_refresh,
        )
    raise ValueError(family)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n_images", type=int, default=1004)
    ap.add_argument("--gen_length", type=int, default=64)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--prefix_refresh", type=int, default=32)
    ap.add_argument("--out_dir", default=RESULTS_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tbl = pq.read_table(AMBER_PARQUET, columns=["id", "image", "query"])
    n_tot = min(args.n_images, tbl.num_rows)
    ids = tbl["id"][:n_tot].to_pylist()
    queries = tbl["query"][:n_tot].to_pylist()
    img_bytes = [x["bytes"] if isinstance(x, dict) else x for x in tbl["image"][:n_tot].to_pylist()]
    del tbl

    tokenizer, model, img_proc, fast_hook = load_llada_v(MODEL_DIR, use_fast_dllm=True)
    attn_state = install_last_layer_attn_capture(model, fast_hook)

    out_paths = {c: os.path.join(args.out_dir, f"{c}.jsonl") for c in args.configs}
    done_maps = {c: load_done_ids(out_paths[c]) for c in args.configs}
    for c in args.configs:
        assert c in AMBER_CONFIGS, f"Unknown config {c}"
        print(f"AMBER {c}: {len(done_maps[c])}/{n_tot} done -> {out_paths[c]}", flush=True)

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
                res = run_one(
                    model, tokenizer, attn_state, full_e, null_e, vspan,
                    c, args.gen_length, args.steps, args.prefix_refresh,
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
            if processed % 20 == 0 or processed == 1 or processed == total_todo:
                dt = time.time() - t0
                rate = dt / max(1, processed)
                eta = rate * (total_todo - processed)
                print(
                    f"[AMBER {i+1:4d}/{n_tot} | todo {processed}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()

    for c in args.configs:
        export_amber_json(out_paths[c], os.path.join(args.out_dir, f"{c}.json"))
    print("ALL AMBER CONFIGS DONE!", flush=True)


if __name__ == "__main__":
    main()
