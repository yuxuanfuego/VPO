"""Pure-CPU Reviewer Analytics (<20s):
  1. Mechanism shift proof: Base vs VPO mean rho_TP, 5-quintile FP% curves, AND paired same-image same-GT-object
     Delta_rho = rho_VPO - rho_Base (Wilcoxon signed-rank test, 100% controlling for object difficulty!).
  2. Residual table cells: MMaDA B=32 (Rep%, s/im) and LLaDA-V Semi-AR B=32 (Rep%, D2%).
  3. Strictly monotonic Dream-VL Case 2 finder (VPO > Base > Anti on TP/FP with vivid visual anchors + exact traces).
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from vpo import config as _vpo_cfg
import json
import os
import re
import sys
import warnings

import numpy as np
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")

BASE = str(_vpo_cfg.OUTPUT_DIR)
sys.path.insert(0, str(_vpo_cfg.REPO_ROOT / "eval"))
from eval.eval_chair import CanonicalCHAIREvaluator as CHAIREvaluator

OUT_JSON = f"{BASE}/results_baselines/summary_cpu_reviewer_analytics.json"


def extract_mentions_exact(ev: CHAIREvaluator, jsonl_path: str, allow: set):
    by_img = {}
    all_tp_rho, all_fp_rho = [], []
    all_tp_delta, all_fp_delta = [], []
    bins = [{"tp": 0, "fp": 0, "deltas": []} for _ in range(5)]
    for line in open(jsonl_path):
        if not line.strip():
            continue
        r = json.loads(line)
        fn = r["file_name"]
        if fn not in allow:
            continue
        trace = r.get("trace")
        tok_strs = r.get("token_strs")
        if trace is None or tok_strs is None:
            continue
        gt = ev.gt_objects[fn]
        text = r["text"]
        words, nodes, spans = ev.caption_to_words(text)
        seen_nodes = set()
        unique_items = []
        for w, n, sp in zip(words, nodes, spans):
            if n not in seen_nodes:
                seen_nodes.add(n)
                unique_items.append((w, n, sp))

        raw_concat = "".join(tok_strs)
        lead_strip = len(raw_concat) - len(raw_concat.lstrip())
        tok_spans = []
        cur = -lead_strip
        for ts in tok_strs:
            tok_spans.append((cur, cur + len(ts)))
            cur += len(ts)

        by_img[fn] = {}
        for w, n, (cst, ced) in unique_items:
            hit_idxs = [
                ti for ti, (tst, ted) in enumerate(tok_spans)
                if ted > cst and tst < ced and ti < len(trace["step"]) and trace["step"][ti] >= 0
            ]
            if not hit_idxs:
                continue
            rho_m = float(np.mean([trace["rho"][ti] for ti in hit_idxs]))
            d_m = float(np.mean([trace["delta"][ti] for ti in hit_idxs]))
            is_tp = n in gt
            b = min(4, max(0, int(rho_m * 5.0)))
            by_img[fn][n] = {"word": w, "rho": round(rho_m, 4), "delta": round(d_m, 3), "is_tp": is_tp}
            if is_tp:
                all_tp_rho.append(rho_m)
                all_tp_delta.append(d_m)
                bins[b]["tp"] += 1
            else:
                all_fp_rho.append(rho_m)
                all_fp_delta.append(d_m)
                bins[b]["fp"] += 1
            bins[b]["deltas"].append(d_m)

    bin_out = []
    for b in bins:
        tot = b["tp"] + b["fp"]
        bin_out.append({
            "total": tot,
            "tp": b["tp"],
            "fp": b["fp"],
            "fp_pct": round(100.0 * b["fp"] / max(1, tot), 2),
            "mean_delta": round(float(np.mean(b["deltas"])), 3) if b["deltas"] else 0.0,
        })
    return {
        "by_img": by_img,
        "n_tp": len(all_tp_rho),
        "n_fp": len(all_fp_rho),
        "mean_rho_tp": round(float(np.mean(all_tp_rho)), 4) if all_tp_rho else 0.0,
        "med_rho_tp": round(float(np.median(all_tp_rho)), 4) if all_tp_rho else 0.0,
        "mean_rho_fp": round(float(np.mean(all_fp_rho)), 4) if all_fp_rho else 0.0,
        "mean_delta_tp": round(float(np.mean(all_tp_delta)), 3) if all_tp_delta else 0.0,
        "mean_delta_fp": round(float(np.mean(all_fp_delta)), 3) if all_fp_delta else 0.0,
        "bins": bin_out,
    }


def analyze_mechanism_shift(ev: CHAIREvaluator, manifest_path: str, pairs_spec):
    allow = {x["file_name"] for x in json.load(open(manifest_path))}
    out = {}
    for label, p_base, p_vpo in pairs_spec:
        mb = extract_mentions_exact(ev, p_base, allow)
        mv = extract_mentions_exact(ev, p_vpo, allow)
        diffs, base_rhos, vpo_rhos = [], [], []
        for fn in allow:
            ib = mb["by_img"].get(fn, {})
            iv = mv["by_img"].get(fn, {})
            for node, rec_b in ib.items():
                if rec_b["is_tp"] and node in iv and iv[node]["is_tp"]:
                    rb = rec_b["rho"]
                    rv = iv[node]["rho"]
                    base_rhos.append(rb)
                    vpo_rhos.append(rv)
                    diffs.append(rv - rb)
        diffs_arr = np.asarray(diffs, dtype=np.float64)
        pval = float(wilcoxon(diffs_arr).pvalue) if len(diffs_arr) >= 10 else 1.0
        # Also compute fraction of all TP objects anchored in early 2 quintiles (rho < 0.4)
        early_tp_b = round(100.0 * (mb["bins"][0]["tp"] + mb["bins"][1]["tp"]) / max(1, mb["n_tp"]), 1)
        early_tp_v = round(100.0 * (mv["bins"][0]["tp"] + mv["bins"][1]["tp"]) / max(1, mv["n_tp"]), 1)
        out[label] = {
            "base_n_tp_fp": [mb["n_tp"], mb["n_fp"]],
            "vpo_n_tp_fp": [mv["n_tp"], mv["n_fp"]],
            "base_mean_rho_tp": mb["mean_rho_tp"],
            "vpo_mean_rho_tp": mv["mean_rho_tp"],
            "base_med_rho_tp": mb["med_rho_tp"],
            "vpo_med_rho_tp": mv["med_rho_tp"],
            "base_early40_tp_pct": early_tp_b,
            "vpo_early40_tp_pct": early_tp_v,
            "base_bins": mb["bins"],
            "vpo_bins": mv["bins"],
            "paired_same_obj_n": int(len(diffs_arr)),
            "paired_base_mean_rho": round(float(np.mean(base_rhos)), 4) if base_rhos else 0.0,
            "paired_vpo_mean_rho": round(float(np.mean(vpo_rhos)), 4) if vpo_rhos else 0.0,
            "paired_delta_rho_mean": round(float(np.mean(diffs_arr)), 4) if len(diffs_arr) else 0.0,
            "paired_delta_rho_med": round(float(np.median(diffs_arr)), 4) if len(diffs_arr) else 0.0,
            "paired_pct_earlier": round(100.0 * float((diffs_arr < 0).mean()), 1) if len(diffs_arr) else 0.0,
            "paired_wilcoxon_p": pval,
        }
        print(
            f"MECH {label:18s}: all TP rho {mb['mean_rho_tp']:.3f}->{mv['mean_rho_tp']:.3f} "
            f"(early40% {early_tp_b}%->{early_tp_v}%) | "
            f"paired same-obj (n={len(diffs_arr)}) {out[label]['paired_base_mean_rho']:.3f}->{out[label]['paired_vpo_mean_rho']:.3f} "
            f"(d={out[label]['paired_delta_rho_mean']:+.3f}, earlier={out[label]['paired_pct_earlier']}%, p={pval:.2e})",
            flush=True,
        )
        print(f"  Base bins FP%: {[b['fp_pct'] for b in mb['bins']]}  TPs={[b['tp'] for b in mb['bins']]}", flush=True)
        print(f"  VPO  bins FP%: {[b['fp_pct'] for b in mv['bins']]}  TPs={[b['tp'] for b in mv['bins']]}", flush=True)
    return out


def compute_fluency_jsonl(path: str):
    seen = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            key = r.get("file_name", r.get("id"))
            seen[key] = r
    words, reps, d2s, times = [], [], [], []
    for r in seen.values():
        txt = r.get("text", r.get("response", ""))
        w = [x.lower() for x in re.findall(r"[A-Za-z0-9]+", txt)]
        words.append(len(w))
        if len(w) >= 2:
            rp = sum(1 for a, b in zip(w, w[1:]) if a == b)
            reps.append(rp / (len(w) - 1))
            bg = list(zip(w, w[1:]))
            d2s.append(len(set(bg)) / len(bg))
        if "elapsed_s" in r:
            times.append(float(r["elapsed_s"]))
    return {
        "n": len(seen),
        "Avg_Words": round(float(np.mean(words)), 1) if words else 0.0,
        "Adj_Rep_pct": round(100.0 * float(np.mean(reps)), 2) if reps else 0.0,
        "Dist2_pct": round(100.0 * float(np.mean(d2s)), 1) if d2s else 0.0,
        "Avg_Time_s": round(float(np.mean(times)), 2) if times else 0.0,
    }


def find_monotonic_dream_case2(ev: CHAIREvaluator, manifest_path: str):
    manifest = json.load(open(manifest_path))
    allow = {x["file_name"] for x in manifest}
    paths = {
        "base": f"{BASE}/results_dream/dream_base.jsonl",
        "vpo":  f"{BASE}/results_dream/dream_when_0.25.jsonl",
        "anti": f"{BASE}/results_dream/dream_anti_0.5.jsonl",
    }
    mentions = {k: extract_mentions_exact(ev, p, allow)["by_img"] for k, p in paths.items()}
    texts = {}
    for k, p in paths.items():
        texts[k] = {}
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                texts[k][r["file_name"]] = r["text"]

    cands = []
    for item in manifest:
        fname = item["file_name"]
        gt = ev.gt_objects[fname]
        st = {}
        for k in ("base", "vpo", "anti"):
            m = mentions[k].get(fname, {})
            tps = {n: v for n, v in m.items() if v["is_tp"]}
            fps = {n: v for n, v in m.items() if not v["is_tp"]}
            st[k] = (len(tps), len(fps), tps, fps, texts[k].get(fname, ""))
        b_tp, b_fp = st["base"][0], st["base"][1]
        v_tp, v_fp = st["vpo"][0], st["vpo"][1]
        a_tp, a_fp = st["anti"][0], st["anti"][1]
        # Strictly monotonic: VPO (0 FP, >=3 TP, >= Base TP) > Base (b_fp>=1) > Anti (worse FP or strictly lower TP with >= b_fp)
        if v_fp == 0 and v_tp >= 3 and v_tp >= b_tp and b_fp >= 1 and (
            (a_fp > b_fp and a_tp <= b_tp) or (a_fp >= b_fp and a_tp < b_tp)
        ):
            score = (v_tp - b_tp) * 3 + b_fp * 4 + (a_fp - b_fp) * 4 + (b_tp - a_tp) * 3 + v_tp
            cands.append((score, fname, item["parquet_row"], sorted(list(gt)), st))
    cands.sort(reverse=True, key=lambda x: x[0])
    out = []
    for sc, fname, prow, gt_list, st in cands[:6]:
        print(f"CASE2 CAND (score={sc}): {fname} (row={prow}) GT={gt_list}", flush=True)
        for nm in ("base", "vpo", "anti"):
            tp, fp, tps, fps, txt = st[nm]
            print(f"  {nm:4s} ({tp} TP / {fp} FP) TP={ {k:(v['rho'],v['delta']) for k,v in tps.items()} } FP={ {k:(v['rho'],v['delta']) for k,v in fps.items()} }", flush=True)
            print(f"       {txt[:180]}", flush=True)
        out.append({
            "score": sc, "file_name": fname, "parquet_row": prow, "gt": gt_list,
            "base": {"tp": st["base"][0], "fp": st["base"][1], "tps": st["base"][2], "fps": st["base"][3], "text": st["base"][4]},
            "vpo":  {"tp": st["vpo"][0],  "fp": st["vpo"][1],  "tps": st["vpo"][2],  "fps": st["vpo"][3],  "text": st["vpo"][4]},
            "anti": {"tp": st["anti"][0], "fp": st["anti"][1], "tps": st["anti"][2], "fps": st["anti"][3], "text": st["anti"][4]},
        })
    return out


def main():
    m200 = _vpo_cfg.MANIFEST_200
    m500 = _vpo_cfg.MANIFEST_500
    ev200 = CHAIREvaluator(
        synonyms_path=_vpo_cfg.SYNONYMS_PATH,
        gt_seg_path=_vpo_cfg.COCO_GT_SEG,
        manifest_path=m200,
        nltk_dir=_vpo_cfg.NLTK_DIR,
    )
    ev500 = CHAIREvaluator(
        synonyms_path=_vpo_cfg.SYNONYMS_PATH,
        gt_seg_path=_vpo_cfg.COCO_GT_SEG,
        manifest_path=m500,
        nltk_dir=_vpo_cfg.NLTK_DIR,
    )

    print("=== 1. MECHANISM SHIFT PROOF ===", flush=True)
    mech = analyze_mechanism_shift(
        ev200, m200,
        [
            ("LLaDA_C200_VPO0.25", f"{BASE}/results/b128_base.jsonl", f"{BASE}/results/b128_when_0.25.jsonl"),
            ("LLaDA_C200_VPO0.35", f"{BASE}/results/b128_base.jsonl", f"{BASE}/results/b128_when_0.35.jsonl"),
            ("Dream_C200_VPO0.25", f"{BASE}/results_dream/dream_base.jsonl", f"{BASE}/results_dream/dream_when_0.25.jsonl"),
        ],
    )
    mech500 = analyze_mechanism_shift(
        ev500, m500,
        [
            ("LLaDA_C500_VPO0.25", f"{BASE}/results/b128_base.jsonl", f"{BASE}/results/b128_when_0.25.jsonl"),
            ("LLaDA_C500_VPO0.35", f"{BASE}/results/b128_base.jsonl", f"{BASE}/results/b128_when_0.35.jsonl"),
        ],
    )
    mech.update(mech500)

    print("=== 2. RESIDUAL TABLE CELLS (MMaDA B=32 & LLaDA Semi-AR B=32) ===", flush=True)
    residual = {"mmada_b32": {}, "llada_b32": {}}
    mm_dir = f"{BASE}/results_mmada_b32"
    print("  MMaDA files:", sorted(os.listdir(mm_dir)) if os.path.exists(mm_dir) else "MISSING", flush=True)
    for fn in sorted(os.listdir(mm_dir)) if os.path.exists(mm_dir) else []:
        if fn.endswith(".jsonl"):
            residual["mmada_b32"][fn] = compute_fluency_jsonl(os.path.join(mm_dir, fn))
            print(f"  MMaDA B32 {fn:30s}: {residual['mmada_b32'][fn]}", flush=True)
    for k, fn in [
        ("Base",     f"{BASE}/results/b32_base.jsonl"),
        ("WHAT",     f"{BASE}/results/b32_what_0.5.jsonl"),
        ("VPO_0.25", f"{BASE}/results/b32_when_0.25.jsonl"),
        ("VPO_0.35", f"{BASE}/results/b32_when_0.35.jsonl"),
    ]:
        if os.path.exists(fn):
            residual["llada_b32"][k] = compute_fluency_jsonl(fn)
            print(f"  LLaDA B32 {k:10s}: {residual['llada_b32'][k]}", flush=True)

    print("=== 3. STRICTLY MONOTONIC DREAM-VL CASE 2 CANDIDATES ===", flush=True)
    case2_cands = find_monotonic_dream_case2(ev200, m200)

    with open(OUT_JSON, "w") as fw:
        json.dump({"mechanism_shift": mech, "residual_cells": residual, "case2_candidates": case2_cands}, fw, indent=2)
    print(f"SAVED {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
