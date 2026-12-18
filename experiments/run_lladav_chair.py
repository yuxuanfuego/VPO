"""Resumable CHAIR-200 sanity-check runner for LLaDA-V Bayesian PMI decoding."""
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
import random
import sys
import time

import pyarrow.parquet as pq
import torch
from PIL import Image

from vpo.sampler import build_prompt_embeds, load_llada_v, vpo_generate

MODEL_DIR = _vpo_cfg.LLADA_V_MODEL
PARQUET = _vpo_cfg.COCO_PARQUET
GT_SEG = _vpo_cfg.COCO_GT_SEG
MANIFEST = _vpo_cfg.MANIFEST_200
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results")

PROMPT = "Describe this image in detail."

PRESET_CONFIGS = {
    # block_length=128 (global diffusion — maximum ordering freedom)
    "b128_base":          dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=False, gamma_when=0.0),
    "b128_anti_0.5":      dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=-0.5),
    "b128_when_0.10":     dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.10),
    "b128_when_0.15":     dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.15),
    "b128_when_0.20":     dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.20),
    "b128_what_0.25":     dict(block_length=128, use_what=True,  gamma_what=0.25, use_when=False, gamma_when=0.0),
    "b128_when_0.25":     dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.25),
    "b128_both_0.25":     dict(block_length=128, use_what=True,  gamma_what=0.25, use_when=True,  gamma_when=0.25),
    "b128_when_0.35":     dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.35),
    "b128_what_0.5":      dict(block_length=128, use_what=True,  gamma_what=0.5,  use_when=False, gamma_when=0.0),
    "b128_when_0.5":      dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.5),
    "b128_both_0.5":      dict(block_length=128, use_what=True,  gamma_what=0.5,  use_when=True,  gamma_when=0.5),
    "b128_what_1.0":      dict(block_length=128, use_what=True,  gamma_what=1.0,  use_when=False, gamma_when=0.0),
    "b128_when_1.0":      dict(block_length=128, use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=1.0),
    "b128_both_1.0":      dict(block_length=128, use_what=True,  gamma_what=1.0,  use_when=True,  gamma_when=1.0),
    # block_length=32 (default semi-AR diffusion)
    "b32_base":           dict(block_length=32,  use_what=False, gamma_what=0.0,  use_when=False, gamma_when=0.0),
    "b32_anti_0.5":       dict(block_length=32,  use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=-0.5),
    "b32_what_0.5":       dict(block_length=32,  use_what=True,  gamma_what=0.5,  use_when=False, gamma_when=0.0),
    "b32_when_0.15":      dict(block_length=32,  use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.15),
    "b32_when_0.20":      dict(block_length=32,  use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.20),
    "b32_when_0.25":      dict(block_length=32,  use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.25),
    "b32_both_0.25":      dict(block_length=32,  use_what=True,  gamma_what=0.25, use_when=True,  gamma_when=0.25),
    "b32_when_0.35":      dict(block_length=32,  use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.35),
    "b32_when_0.5":       dict(block_length=32,  use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.5),
    "b32_both_0.5":       dict(block_length=32,  use_what=True,  gamma_what=0.5,  use_when=True,  gamma_when=0.5),
}


def ensure_manifest(parquet_path: str, gt_seg_path: str, manifest_path: str, manifest_size: int = 200, n_images: int = 200, seed: int = 42):
    existing = []
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            existing = json.load(f)
        if len(existing) >= max(manifest_size, n_images):
            return existing[:n_images]

    seg_imgs = set()
    with open(gt_seg_path) as f:
        for line in f:
            seg_imgs.add(json.loads(line)["image"])

    tbl = pq.read_table(parquet_path, columns=["file_name", "answer", "id"])
    fnames = tbl["file_name"].to_pylist()
    answers = tbl["answer"].to_pylist()
    ids = tbl["id"].to_pylist()

    existing_rows = {x["parquet_row"] for x in existing}
    target_n = max(manifest_size, n_images)
    need_extra = target_n - len(existing)
    valid_idxs = [i for i, fn in enumerate(fnames) if fn in seg_imgs and i not in existing_rows]
    rng = random.Random(seed + len(existing))
    extra = rng.sample(valid_idxs, need_extra)
    manifest = list(existing) + [
        {
            "parquet_row": i,
            "file_name": fnames[i],
            "id": ids[i],
            "captions": answers[i],
        }
        for i in extra
    ]
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest ready with {len(manifest)} images (preserved {len(existing)} existing, added {len(extra)}) at {manifest_path}")
    return manifest[:n_images]


def load_done(path: str):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(json.loads(line)["file_name"])
                    except Exception:
                        pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n_images", type=int, default=200)
    ap.add_argument("--gen_length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--null_mode", default="drop", choices=["drop", "mask_embed", "zero_embed"])
    ap.add_argument("--prefix_refresh", type=int, default=16)
    ap.add_argument("--no_fast_dllm", action="store_true")
    ap.add_argument("--no_trace", action="store_true")
    ap.add_argument("--delta_clip", type=float, default=None)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--manifest_size", type=int, default=200)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    manifest = ensure_manifest(PARQUET, GT_SEG, args.manifest, manifest_size=max(args.manifest_size, args.n_images), n_images=args.n_images, seed=42)

    # Check which configs actually have remaining work
    out_paths = {}
    done_sets = {}
    for cfg in args.configs:
        assert cfg in PRESET_CONFIGS, f"Unknown config {cfg}. Available: {list(PRESET_CONFIGS)}"
        fname = f"{cfg}{('_' + args.tag) if args.tag else ''}.jsonl"
        p = os.path.join(RESULTS_DIR, fname)
        out_paths[cfg] = p
        done_sets[cfg] = load_done(p)
        print(f"Config {cfg}: {len(done_sets[cfg])}/{len(manifest)} already done -> {p}")

    # Load only needed images from parquet into memory (200 JPEGs ~ 30 MB)
    tbl = pq.read_table(PARQUET, columns=["image"])
    img_bytes_map = {item["file_name"]: tbl["image"][item["parquet_row"]].as_py()["bytes"] for item in manifest}
    del tbl

    use_fast = not args.no_fast_dllm
    tokenizer, model, img_proc, _ = load_llada_v(MODEL_DIR, use_fast_dllm=use_fast)

    # Interleave per image so full_embeds / null_embeds (SigLIP encoding!) are computed ONLY ONCE per image!
    files_fh = {cfg: open(out_paths[cfg], "a", buffering=1) for cfg in args.configs}
    t_global = time.time()
    processed_this_run = 0
    total_todo = sum(1 for item in manifest if any(item["file_name"] not in done_sets[c] for c in args.configs))
    try:
        for idx, item in enumerate(manifest):
            fn = item["file_name"]
            pending_cfgs = [c for c in args.configs if fn not in done_sets[c]]
            if not pending_cfgs:
                continue

            img = Image.open(io.BytesIO(img_bytes_map[fn])).convert("RGB")
            full_e, null_e, vspan = build_prompt_embeds(model, tokenizer, img_proc, img, PROMPT)

            for cfg in pending_cfgs:
                cdict = PRESET_CONFIGS[cfg]
                rec_tr = not args.no_trace
                nm = args.null_mode if (cdict["use_what"] or cdict["use_when"] or rec_tr) else "none"
                res = vpo_generate(
                    model,
                    tokenizer,
                    full_e,
                    null_e,
                    vspan,
                    gen_length=args.gen_length,
                    steps=args.steps,
                    block_length=cdict["block_length"],
                    use_what=cdict["use_what"],
                    gamma_what=cdict["gamma_what"],
                    use_when=cdict["use_when"],
                    gamma_when=cdict["gamma_when"],
                    beta=args.beta,
                    null_mode=nm,
                    delta_clip=args.delta_clip,
                    use_fast_dllm=use_fast,
                    prefix_refresh_interval=args.prefix_refresh,
                    record_trace=rec_tr,
                )
                record = {
                    "idx": idx,
                    "file_name": fn,
                    "config": cfg,
                    **res,
                }
                files_fh[cfg].write(json.dumps(record, ensure_ascii=False) + "\n")
                done_sets[cfg].add(fn)

            del full_e, null_e
            processed_this_run += 1
            if processed_this_run % 10 == 0 or processed_this_run == 1 or processed_this_run == total_todo:
                dt = time.time() - t_global
                rate = dt / max(1, processed_this_run)
                eta = rate * (total_todo - processed_this_run)
                print(
                    f"[{idx+1:3d}/{len(manifest)} | todo {processed_this_run}/{total_todo}] {fn} | elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in files_fh.values():
            fh.close()
        torch.cuda.empty_cache()

    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
