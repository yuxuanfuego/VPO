"""Resumable multi-token CoT evaluation on HallusionBench, MMStar, and POPE for LLaDA-V.

Tests whether Visual-PMI unmask ordering (When) improves reasoning-based
visual hallucination resistance (HallusionBench, POPE-adv) and preserves/boosts
general multimodal reasoning (MMStar) when generating multi-token explanations
before committing the final answer.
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
import random
import re
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from vpo.sampler import build_prompt_embeds, load_llada_v, vpo_generate

MODEL_DIR = _vpo_cfg.LLADA_V_MODEL
BENCH_DIR = _vpo_cfg.BENCH_DIR
OUT_ROOT = str(_vpo_cfg.OUTPUT_DIR / "results_bench")

CONFIGS = {
    "base":      dict(use_what=False, gamma_what=0.0,  use_when=False, gamma_when=0.0),
    "anti_0.5":  dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=-0.5),
    "what_0.5":  dict(use_what=True,  gamma_what=0.5,  use_when=False, gamma_when=0.0),
    "when_0.25": dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.25),
    "when_0.35": dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.35),
    "both_0.25": dict(use_what=True,  gamma_what=0.25, use_when=True,  gamma_when=0.25),
}


def parse_yes_no(text: str):
    t = text.strip()
    # Priority 1: explicit "Answer: Yes/No"
    m = re.findall(r"(?:final\s+)?answer\s*[:\-is]+\s*\*?\*?(yes|no)\b", t, flags=re.I)
    if m:
        return m[-1].lower()
    # Priority 2: leading Yes/No
    m = re.match(r"^\s*(yes|no)\b", t, flags=re.I)
    if m:
        return m.group(1).lower()
    # Priority 3: last standalone yes/no in text
    m = re.findall(r"\b(yes|no)\b", t, flags=re.I)
    if m:
        return m[-1].lower()
    return "unknown"


def parse_mcq(text: str):
    t = text.strip()
    m = re.findall(r"(?:final\s+)?answer\s*[:\-is]+\s*\*?\*?\(?([A-D])\)?\b", t, flags=re.I)
    if m:
        return m[-1].upper()
    m = re.findall(r"(?:option|choice)\s+\(?([A-D])\)?\b", t, flags=re.I)
    if m:
        return m[-1].upper()
    m = re.match(r"^\s*\(?([A-D])\)?(?:[\.\)\:\s]|$)", t)
    if m:
        return m.group(1).upper()
    m = re.findall(r"\b([A-D])\b", t)
    if m:
        return m[-1].upper()
    return "unknown"


def load_benchmark(bench: str, n_samples: int, seed: int = 42):
    rng = random.Random(seed)
    items = []
    if bench == "hallusion":
        p = f"{BENCH_DIR}/HallusionBench/data/image-00000-of-00001.parquet"
        tbl = pq.read_table(p)
        # All 951 rows in image-00000-of-00001.parquet have images (visual_input=="1": 447 orig, "2": 504 edited/illusion).
        idxs = [i for i in range(len(tbl)) if tbl["image"][i].as_py() is not None]
        if n_samples > 0 and n_samples < len(idxs):
            idxs = rng.sample(idxs, n_samples)
        for i in idxs:
            img_obj = tbl["image"][i].as_py()
            if img_obj is None:
                continue
            gt_raw = str(tbl["gt_answer"][i].as_py()).strip()
            gt = "yes" if gt_raw in ("1", "yes", "Yes") else "no"
            q = tbl["question"][i].as_py().strip()
            prompt = (
                f"{q}\nBriefly examine the image in 1-2 sentences, then conclude with "
                "'Answer: Yes' or 'Answer: No'."
            )
            items.append(
                {
                    "uid": f"hb_{i}_{tbl['question_id'][i].as_py()}",
                    "category": f"{tbl['category'][i].as_py()}/{tbl['subcategory'][i].as_py()}",
                    "visual_input": str(tbl["visual_input"][i].as_py()),
                    "gt": gt,
                    "prompt": prompt,
                    "img_bytes": img_obj["bytes"],
                    "parser": "yesno",
                }
            )
    elif bench == "mmstar":
        p = f"{BENCH_DIR}/MMStar/mmstar.parquet"
        tbl = pq.read_table(p)
        idxs = list(range(len(tbl)))
        if n_samples > 0 and n_samples < len(idxs):
            idxs = rng.sample(idxs, n_samples)
        for i in idxs:
            img_obj = tbl["image"][i].as_py()
            if isinstance(img_obj, dict):
                ib = img_obj["bytes"]
            else:
                ib = img_obj
            q = tbl["question"][i].as_py().strip()
            gt = str(tbl["answer"][i].as_py()).strip().upper()
            prompt = (
                f"{q}\nBriefly explain what you see in the image in 1-2 sentences, "
                "then conclude with 'Answer: X' where X is A, B, C, or D."
            )
            items.append(
                {
                    "uid": f"ms_{tbl['index'][i].as_py()}",
                    "category": str(tbl["category"][i].as_py()),
                    "gt": gt,
                    "prompt": prompt,
                    "img_bytes": ib,
                    "parser": "mcq",
                }
            )
    elif bench == "pope_adv":
        p = f"{BENCH_DIR}/POPE/Full/adversarial-00000-of-00001.parquet"
        tbl = pq.read_table(p)
        idxs = list(range(len(tbl)))
        if n_samples > 0 and n_samples < len(idxs):
            idxs = rng.sample(idxs, n_samples)
        for i in idxs:
            img_obj = tbl["image"][i].as_py()
            q = tbl["question"][i].as_py().strip()
            gt = str(tbl["answer"][i].as_py()).strip().lower()
            prompt = (
                f"{q}\nAnswer in one brief sentence ending with "
                "'Answer: Yes' or 'Answer: No'."
            )
            items.append(
                {
                    "uid": f"pope_{tbl['question_id'][i].as_py()}",
                    "category": str(tbl["category"][i].as_py()),
                    "gt": gt,
                    "prompt": prompt,
                    "img_bytes": img_obj["bytes"],
                    "parser": "yesno",
                }
            )
    else:
        raise ValueError(bench)
    return items


def summarize(bench: str, path: str):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    n = len(rows)
    correct = sum(1 for r in rows if r["pred"] == r["gt"])
    unk = sum(1 for r in rows if r["pred"] == "unknown")
    yes_r = sum(1 for r in rows if r["pred"] == "yes") / max(1, n)
    if rows and rows[0]["gt"] in ("yes", "no"):
        tp = sum(1 for r in rows if r["pred"] == "yes" and r["gt"] == "yes")
        fp = sum(1 for r in rows if r["pred"] == "yes" and r["gt"] == "no")
        fn = sum(1 for r in rows if r["pred"] == "no" and r["gt"] == "yes")
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        extra = f"Prec={100*prec:5.1f} Rec={100*rec:5.1f} F1={100*f1:5.1f} Yes%={100*yes_r:4.1f}"
    else:
        extra = ""
    avg_tok = float(np.mean([r["num_tokens"] for r in rows])) if rows else 0.0
    print(
        f"  {os.path.basename(path):30s} | N={n:3d} | Acc={100*correct/max(1,n):5.2f}% | Unk={unk:2d} | Tok={avg_tok:4.1f} | {extra}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["hallusion", "mmstar", "pope_adv"])
    ap.add_argument("--configs", nargs="+", default=["base", "what_0.5", "when_0.25"])
    ap.add_argument("--n_samples", type=int, default=300)
    ap.add_argument("--gen_length", type=int, default=64)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--block_length", type=int, default=64)
    ap.add_argument("--prefix_refresh", type=int, default=32)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.join(OUT_ROOT, args.bench)
    os.makedirs(out_dir, exist_ok=True)
    out_paths = {c: os.path.join(out_dir, f"{args.bench}_{c}.jsonl") for c in args.configs}

    if args.eval_only:
        print(f"=== {args.bench} Summary ===")
        for c in args.configs:
            if os.path.exists(out_paths[c]):
                summarize(args.bench, out_paths[c])
        return

    items = load_benchmark(args.bench, args.n_samples, seed=42)
    done_sets = {}
    for c in args.configs:
        s = set()
        if os.path.exists(out_paths[c]):
            for l in open(out_paths[c]):
                if l.strip():
                    s.add(json.loads(l)["uid"])
        done_sets[c] = s
        print(f"[{args.bench}] {c}: {len(s)}/{len(items)} done", flush=True)

    tok, model, img_proc, _ = load_llada_v(MODEL_DIR, use_fast_dllm=True)
    fhs = {c: open(out_paths[c], "a", buffering=1) for c in args.configs}
    t0 = time.time()
    todo_cnt = 0
    total_todo = sum(1 for it in items if any(it["uid"] not in done_sets[c] for c in args.configs))
    try:
        for idx, it in enumerate(items):
            uid = it["uid"]
            pending = [c for c in args.configs if uid not in done_sets[c]]
            if not pending:
                continue
            img = Image.open(io.BytesIO(it["img_bytes"])).convert("RGB")
            full_e, null_e, vspan = build_prompt_embeds(model, tok, img_proc, img, it["prompt"])
            for c in pending:
                cd = CONFIGS[c]
                need_null = cd["use_what"] or cd["use_when"]
                res = vpo_generate(
                    model, tok, full_e, null_e, vspan,
                    gen_length=args.gen_length,
                    steps=args.steps,
                    block_length=args.block_length,
                    use_what=cd["use_what"],
                    gamma_what=cd["gamma_what"],
                    use_when=cd["use_when"],
                    gamma_when=cd["gamma_when"],
                    beta=args.beta,
                    null_mode="drop" if need_null else "none",
                    use_fast_dllm=True,
                    prefix_refresh_interval=args.prefix_refresh,
                    record_trace=False,
                )
                pred = parse_yes_no(res["text"]) if it["parser"] == "yesno" else parse_mcq(res["text"])
                rec = {
                    "idx": idx,
                    "uid": uid,
                    "category": it["category"],
                    "visual_input": it.get("visual_input", ""),
                    "gt": it["gt"],
                    "pred": pred,
                    "text": res["text"],
                    "num_tokens": res["num_tokens"],
                    "elapsed_s": res["elapsed_s"],
                }
                fhs[c].write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_sets[c].add(uid)
            del full_e, null_e
            todo_cnt += 1
            if todo_cnt % 25 == 0 or todo_cnt == 1 or todo_cnt == total_todo:
                dt = time.time() - t0
                rate = dt / todo_cnt
                eta = rate * (total_todo - todo_cnt)
                print(f"[{args.bench} {todo_cnt:3d}/{total_todo}] elapsed={dt/60:.1f}m | avg={rate:.1f}s/q | ETA={eta/60:.1f}m", flush=True)
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()

    print(f"\n=== {args.bench} Final Summary ===", flush=True)
    for c in args.configs:
        summarize(args.bench, out_paths[c])


if __name__ == "__main__":
    main()
