"""Stage 2B: Second open-weight VLM-as-a-Judge using Qwen3-VL-4B-Instruct (pix env, transformers 4.57.6)
on CHAIR-200 (N=200) comparing Base, VPO (0.35), VIGOR, and VRCD+VPO (0.25) across 4 axes (1-5),
plus inter-judge agreement with Qwen2.5-VL-3B-Instruct (Spearman rho & pairwise win-rate agreement).
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from vpo import config as _vpo_cfg
import gc
import io
import json
import os
import re
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

BASE = str(_vpo_cfg.OUTPUT_DIR)
MANIFEST_200 = _vpo_cfg.MANIFEST_200
IMG_CACHE_DIR = f"{BASE}/tmp/chair200_imgs"
MODEL_PATH = _vpo_cfg.QWEN3_JUDGE_MODEL
JUDGE_JSONL = f"{BASE}/results_baselines/qwen3vl4b_judge_n200.jsonl"
Q25_JSONL = f"{BASE}/results_baselines/qwen25vl_judge_n200.jsonl"
OUT_JSON = f"{BASE}/results_baselines/summary_qwen3vl4b_judge.json"


def load_texts(path: str, allow_fnames):
    by_fn = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                fn = r.get("file_name")
                if fn in allow_fnames:
                    by_fn[fn] = r.get("text", "").strip()
    return by_fn


def parse_scores(txt: str):
    m = re.search(r"\{[^}]+\}", txt)
    if m:
        try:
            d = json.loads(m.group(0))
            vals = {}
            for k in ("obj", "attr_rel", "detail", "fluency"):
                v = float(d[k])
                if 1.0 <= v <= 5.0:
                    vals[k] = v
            if len(vals) == 4:
                return vals
        except Exception:
            pass
    vals = {}
    for k in ("obj", "attr_rel", "detail", "fluency"):
        mm = re.search(rf'"{k}"\s*:\s*([1-5](?:\.\d)?)', txt)
        if mm:
            vals[k] = float(mm.group(1))
    return vals if len(vals) == 4 else None


def paired_boot_p(a, b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    obs = float(diff.mean())
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return round(obs, 3), round(min(1.0, p), 4)


def spearman_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return round(float((rx * ry).sum() / denom), 4) if denom > 0 else 0.0


@torch.no_grad()
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_images", type=int, default=200)
    args = ap.parse_args()

    print("=== [STAGE 2B] Loading local Qwen3-VL-4B-Instruct ===", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
    ).to("cuda:0").eval()

    manifest = json.load(open(MANIFEST_200))[: args.max_images]
    m200 = {x["file_name"] for x in manifest}
    methods = {
        "Base":     load_texts(f"{BASE}/results/b128_base.jsonl", m200),
        "VPO_0.35": load_texts(f"{BASE}/results/b128_when_0.35.jsonl", m200),
        "VIGOR":    load_texts(f"{BASE}/results_baselines/b128_vigor.jsonl", m200),
        "VRCD_VPO": load_texts(f"{BASE}/results_baselines/b128_vrcd_when_0.25.jsonl", m200),
    }

    done = {}
    if os.path.exists(JUDGE_JSONL):
        for line in open(JUDGE_JSONL):
            if line.strip():
                r = json.loads(line)
                done[(r["file_name"], r["method"])] = r["scores"]

    prompt_tpl = (
        "You are a strict image-caption evaluator. Rate the caption below against the image on four 1-5 integer scales:\n"
        "- obj: Object faithfulness (5=no hallucinated objects, 1=many nonexistent objects)\n"
        "- attr_rel: Attribute & spatial/action relation accuracy (5=all colors/counts/relations accurate, 1=many wrong)\n"
        "- detail: Visual completeness and informative detail (5=rich & thorough, 1=vague/sparse)\n"
        "- fluency: Grammatical fluency and naturalness (5=clean prose, 1=broken grammar or word repetition)\n"
        "Caption: \"{cap}\"\n"
        "Output ONLY valid JSON with keys obj, attr_rel, detail, fluency. Example: {{\"obj\":4,\"attr_rel\":4,\"detail\":4,\"fluency\":5}}"
    )

    fh = open(JUDGE_JSONL, "a", buffering=1)
    t0 = time.time()
    n_done = 0
    total_todo = sum(1 for item in manifest for m in methods if (item["file_name"], m) not in done)
    try:
        for idx, item in enumerate(manifest):
            fn = item["file_name"]
            pending = [m for m in methods if (fn, m) not in done]
            if not pending:
                continue
            img = Image.open(os.path.join(IMG_CACHE_DIR, fn)).convert("RGB")
            img.thumbnail((512, 512))
            for m in pending:
                cap = methods[m][fn]
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": prompt_tpl.format(cap=cap.replace('"', "'"))},
                        ],
                    }
                ]
                inputs = processor.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to("cuda:0")
                out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
                gen_txt = processor.batch_decode(
                    out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
                )[0].strip()
                sc = parse_scores(gen_txt)
                if sc is None:
                    sc = {"obj": 3.0, "attr_rel": 3.0, "detail": 3.0, "fluency": 3.0}
                rec = {"file_name": fn, "method": m, "scores": sc, "raw": gen_txt}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[(fn, m)] = sc
                n_done += 1
            if (idx + 1) % 25 == 0 or idx == 0 or idx + 1 == len(manifest):
                dt = time.time() - t0
                rate = dt / max(1, n_done)
                eta = rate * max(0, total_todo - n_done)
                print(
                    f"[2B Qwen3-VL {idx+1:3d}/200 | done {n_done}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        fh.close()
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    axes = ["obj", "attr_rel", "detail", "fluency"]
    summary = {}
    per_m = {m: {ax: [] for ax in axes} for m in methods}
    for item in manifest:
        fn = item["file_name"]
        for m in methods:
            sc = done[(fn, m)]
            for ax in axes:
                per_m[m][ax].append(sc[ax])
    for m in methods:
        row = {ax: round(float(np.mean(per_m[m][ax])), 3) for ax in axes}
        row["mean"] = round(float(np.mean([row[ax] for ax in axes])), 3)
        summary[m] = row
        print(f"  QWEN3-VL-4B {m:10s}: {row}", flush=True)

    pairs = {}
    for a, b in [("Base", "VPO_0.35"), ("Base", "VRCD_VPO"), ("Base", "VIGOR"), ("VIGOR", "VPO_0.35"), ("VIGOR", "VRCD_VPO")]:
        pairs[f"{a}_vs_{b}"] = {}
        for ax in axes:
            diff, p = paired_boot_p(per_m[a][ax], per_m[b][ax])
            pairs[f"{a}_vs_{b}"][ax] = {"diff": diff, "p": p}
        ma = np.mean([per_m[a][ax] for ax in axes], axis=0)
        mb = np.mean([per_m[b][ax] for ax in axes], axis=0)
        diff, p = paired_boot_p(ma, mb)
        pairs[f"{a}_vs_{b}"]["mean"] = {"diff": diff, "p": p}
        print(f"  PAIR {a} vs {b}: {pairs[f'{a}_vs_{b}']}", flush=True)

    # Inter-judge agreement with Qwen2.5-VL-3B
    agree = {}
    if os.path.exists(Q25_JSONL):
        q25 = {}
        for line in open(Q25_JSONL):
            if line.strip():
                r = json.loads(line)
                q25[(r["file_name"], r["method"])] = r["scores"]
        all_v25, all_v3 = [], []
        ax_corr = {}
        for ax in axes:
            xs, ys = [], []
            for item in manifest:
                fn = item["file_name"]
                for m in methods:
                    if (fn, m) in q25 and (fn, m) in done:
                        xs.append(q25[(fn, m)][ax])
                        ys.append(done[(fn, m)][ax])
            ax_corr[ax] = spearman_corr(xs, ys)
        for item in manifest:
            fn = item["file_name"]
            for m in methods:
                if (fn, m) in q25 and (fn, m) in done:
                    all_v25.append(np.mean([q25[(fn, m)][ax] for ax in axes]))
                    all_v3.append(np.mean([done[(fn, m)][ax] for ax in axes]))
        agree["mean_spearman_rho"] = spearman_corr(all_v25, all_v3)
        agree["per_axis_spearman"] = ax_corr
        # Non-tie pairwise agreement on VRCD_VPO vs VIGOR and VRCD_VPO vs Base
        for a, b in [("Base", "VRCD_VPO"), ("VIGOR", "VRCD_VPO")]:
            same, tot = 0, 0
            for item in manifest:
                fn = item["file_name"]
                d25 = np.mean([q25[(fn, b)][ax] - q25[(fn, a)][ax] for ax in axes])
                d3 = np.mean([done[(fn, b)][ax] - done[(fn, a)][ax] for ax in axes])
                if abs(d25) > 1e-6 and abs(d3) > 1e-6:
                    tot += 1
                    if (d25 > 0) == (d3 > 0):
                        same += 1
            agree[f"nontie_agree_{a}_vs_{b}"] = {"agree_pct": round(100.0 * same / max(1, tot), 1), "n_nontie": tot}
        print(f"  INTER-JUDGE AGREEMENT (Qwen2.5-VL-3B vs Qwen3-VL-4B): {agree}", flush=True)

    with open(OUT_JSON, "w") as fw:
        json.dump({"summary": summary, "pairs": pairs, "inter_judge": agree}, fw, indent=2)
    print(f"SAVED {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
