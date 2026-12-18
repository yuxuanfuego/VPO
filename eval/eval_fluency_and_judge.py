"""GPU Stage 2:
  Part A: GPT-2-Large Perplexity (PPL) across LLaDA-V CHAIR-500, CHAIR-200 ablations, and Dream-VL CHAIR-200.
  Part B: Open-weight Qwen2.5-VL-7B-Instruct blind VLM-as-a-Judge on CHAIR-200 (N=200) comparing
          Base, VPO (0.35), VIGOR, and VRCD+VPO (0.25) across 4 axes (1-5):
          Object Faithfulness, Attribute/Relation Accuracy, Visual Detail, Grammatical Fluency.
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
import math
import os
import re
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

BASE = str(_vpo_cfg.OUTPUT_DIR)
PARQUET = _vpo_cfg.COCO_PARQUET
MANIFEST_200 = _vpo_cfg.MANIFEST_200
MANIFEST_500 = _vpo_cfg.MANIFEST_500
OUT_JSON = f"{BASE}/results_baselines/summary_ppl_and_vlmjudge.json"


def load_texts(path: str, allow_fnames=None):
    by_fn = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                fn = r.get("file_name")
                if allow_fnames is not None and fn not in allow_fnames:
                    continue
                by_fn[fn] = r.get("text", r.get("response", "")).strip()
    return by_fn


@torch.no_grad()
def compute_gpt2_ppl(model, tok, texts):
    total_nll = 0.0
    total_toks = 0
    cap_ppls = []
    for t in texts:
        if not t or len(t.split()) < 3:
            continue
        enc = tok(t, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        ids = enc["input_ids"]
        if ids.shape[1] < 2:
            continue
        out = model(input_ids=ids, labels=ids)
        n_pred = ids.shape[1] - 1
        loss = float(out.loss.item())
        if math.isfinite(loss):
            total_nll += loss * n_pred
            total_toks += n_pred
            cap_ppls.append(math.exp(min(loss, 20.0)))
    corpus_ppl = math.exp(total_nll / max(1, total_toks))
    return {
        "n": len(cap_ppls),
        "corpus_ppl": round(corpus_ppl, 2),
        "median_ppl": round(float(np.median(cap_ppls)), 2) if cap_ppls else 0.0,
    }


def run_part_a():
    print("=== [PART A] Loading local Mistral-7B-Instruct-v0.3 for Fluency PPL ===", flush=True)
    m_path = _vpo_cfg.MISTRAL_PPL_MODEL
    tok = AutoTokenizer.from_pretrained(m_path)
    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda:0"
    ).eval()

    m500 = {x["file_name"] for x in json.load(open(MANIFEST_500))}
    m200 = {x["file_name"] for x in json.load(open(MANIFEST_200))}

    chair500_files = {
        "Base":         f"{BASE}/results/b128_base.jsonl",
        "WHAT":         f"{BASE}/results/b128_what_0.5.jsonl",
        "AAR":          f"{BASE}/results_baselines/b128_aar.jsonl",
        "VISAGE":       f"{BASE}/results_baselines/b128_visage.jsonl",
        "VIG_Sampler":  f"{BASE}/results_baselines/b128_vig_sampler.jsonl",
        "StepRefine":   f"{BASE}/results_baselines/b128_steprefine.jsonl",
        "VRCD":         f"{BASE}/results_baselines/b128_vrcd.jsonl",
        "VIGOR":        f"{BASE}/results_baselines/b128_vigor.jsonl",
        "VRCD_VPO":     f"{BASE}/results_baselines/b128_vrcd_when_0.25.jsonl",
        "VPO_0.25":     f"{BASE}/results/b128_when_0.25.jsonl",
        "VPO_0.35":     f"{BASE}/results/b128_when_0.35.jsonl",
        "Base_Exact":   f"{BASE}/results/b128_base_exact.jsonl",
        "VPO_Exact":    f"{BASE}/results/b128_when_0.25_exact.jsonl",
    }
    chair200_abl = {
        "Anti":          f"{BASE}/results/b128_anti_0.5.jsonl",
        "Random":        f"{BASE}/results_baselines/b128_random_order.jsonl",
        "Drop_PureGain": f"{BASE}/results_baselines/b128_drop_puregain.jsonl",
        "Mask_VPO_0.35": f"{BASE}/results_baselines/b128_mask_vpo_0.35.jsonl",
        "Drop_VPO_0.35": f"{BASE}/results/b128_when_0.35.jsonl",
        "Mask_VIGOR":    f"{BASE}/results_baselines/b128_vigor.jsonl",
        "Base_200":      f"{BASE}/results/b128_base.jsonl",
    }
    dream_files = {
        "Dream_Anti":     f"{BASE}/results_dream/dream_anti_0.5.jsonl",
        "Dream_Base":     f"{BASE}/results_dream/dream_base.jsonl",
        "Dream_AAR":      f"{BASE}/results_dream/dream_aar.jsonl",
        "Dream_VRCD":     f"{BASE}/results_dream/dream_vrcd.jsonl",
        "Dream_VIGOR":    f"{BASE}/results_dream/dream_vigor.jsonl",
        "Dream_VPO_0.25": f"{BASE}/results_dream/dream_when_0.25.jsonl",
        "Dream_VRCD_VPO": f"{BASE}/results_dream/dream_vrcd_vpo_0.25.jsonl",
    }

    res = {"chair500": {}, "chair200_abl": {}, "dream200": {}}
    for k, p in chair500_files.items():
        if os.path.exists(p):
            res["chair500"][k] = compute_gpt2_ppl(model, tok, list(load_texts(p, m500).values()))
            print(f"  PPL CHAIR-500 {k:14s}: {res['chair500'][k]}", flush=True)
    for k, p in chair200_abl.items():
        if os.path.exists(p):
            res["chair200_abl"][k] = compute_gpt2_ppl(model, tok, list(load_texts(p, m200).values()))
            print(f"  PPL CHAIR-200 {k:14s}: {res['chair200_abl'][k]}", flush=True)
    for k, p in dream_files.items():
        if os.path.exists(p):
            res["dream200"][k] = compute_gpt2_ppl(model, tok, list(load_texts(p, m200).values()))
            print(f"  PPL Dream-200 {k:14s}: {res['dream200'][k]}", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return res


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
    # Regex fallback
    vals = {}
    for k in ("obj", "attr_rel", "detail", "fluency"):
        mm = re.search(rf'"{k}"\s*:\s*([1-5](?:\.\d)?)', txt)
        if mm:
            vals[k] = float(mm.group(1))
    return vals if len(vals) == 4 else None


def paired_boot_p(a, b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = b - a
    obs = float(diff.mean())
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return round(obs, 3), round(min(1.0, p), 4)


@torch.no_grad()
def run_part_b():
    print("=== [PART B] Loading local Qwen2.5-VL-3B-Instruct for blind VLM-as-a-Judge (N=200) ===", flush=True)
    from transformers import Qwen2_5_VLForConditionalGeneration

    model_id = _vpo_cfg.QWEN25_JUDGE_MODEL
    processor = AutoProcessor.from_pretrained(model_id, max_pixels=512 * 512)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    ).eval()

    manifest = json.load(open(MANIFEST_200))
    m200 = {x["file_name"] for x in manifest}
    tbl = pq.read_table(PARQUET, columns=["image"])
    img_bytes_map = {item["file_name"]: tbl["image"][item["parquet_row"]].as_py()["bytes"] for item in manifest}
    del tbl

    methods = {
        "Base":     load_texts(f"{BASE}/results/b128_base.jsonl", m200),
        "VPO_0.35": load_texts(f"{BASE}/results/b128_when_0.35.jsonl", m200),
        "VIGOR":    load_texts(f"{BASE}/results_baselines/b128_vigor.jsonl", m200),
        "VRCD_VPO": load_texts(f"{BASE}/results_baselines/b128_vrcd_when_0.25.jsonl", m200),
    }

    judge_jsonl = f"{BASE}/results_baselines/qwen25vl_judge_n200.jsonl"
    done = {}
    if os.path.exists(judge_jsonl):
        for line in open(judge_jsonl):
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

    fh = open(judge_jsonl, "a", buffering=1)
    t0 = time.time()
    n_done = 0
    total_todo = sum(1 for item in manifest for m in methods if (item["file_name"], m) not in done)
    try:
        for idx, item in enumerate(manifest):
            fn = item["file_name"]
            pending = [m for m in methods if (fn, m) not in done]
            if not pending:
                continue
            img = Image.open(io.BytesIO(img_bytes_map[fn])).convert("RGB")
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
                text_in = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text_in], images=[img], return_tensors="pt").to("cuda:0")
                out_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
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
                    f"[JUDGE {idx+1:3d}/200 | done {n_done}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        fh.close()
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate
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
        print(f"  VLM-JUDGE {m:10s}: {row}", flush=True)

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

    return {"summary": summary, "pairs": pairs}


def main():
    ppl_res = run_part_a()
    judge_res = run_part_b()
    out = {"ppl": ppl_res, "vlm_judge": judge_res}
    with open(OUT_JSON, "w") as fw:
        json.dump(out, fw, indent=2)
    print(f"SAVED {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
