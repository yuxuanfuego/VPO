import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from vpo import config as _vpo_cfg
import json
import sys
import numpy as np
from scipy.stats import mannwhitneyu
from eval import eval_chair as ec

BASE_DIR = str(_vpo_cfg.OUTPUT_DIR / "results")


def auroc(pos_vals, neg_vals):
    u, p = mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
    return u / (len(pos_vals) * len(neg_vals)), p


def extract_obj_records(ev, path):
    recs = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            gt = ev.gt_objects[r["file_name"]]
            words, nodes, spans = ev.caption_to_words(r["text"])
            seen = set()
            tok_strs = r["token_strs"]
            tr = r["trace"]
            raw = "".join(tok_strs)
            lead = len(raw) - len(raw.lstrip())
            tspans, cur = [], -lead
            for ts in tok_strs:
                tspans.append((cur, cur + len(ts)))
                cur += len(ts)
            for w, n, (cst, ced) in zip(words, nodes, spans):
                if n in seen:
                    continue
                seen.add(n)
                hits = [
                    ti
                    for ti, (a, b) in enumerate(tspans)
                    if b > cst and a < ced and ti < len(tr["step"]) and tr["step"][ti] >= 0
                ]
                if not hits:
                    continue
                recs.append(
                    {
                        "fp": 0 if n in gt else 1,
                        "word": w,
                        "node": n,
                        "gt": sorted(gt),
                        "file": r["file_name"][-10:],
                        "pos": float(np.mean(hits)) / max(1, len(tok_strs)),
                        "rho": float(np.mean([tr["rho"][t] for t in hits])),
                        "log_p": float(np.mean([tr["log_p"][t] for t in hits])),
                        "log_p_null": float(np.mean([tr["log_p_null"][t] for t in hits])),
                        "delta": float(np.mean([tr["delta"][t] for t in hits])),
                        "delta_1st": float(tr["delta"][hits[0]]),
                        "ent_p": float(np.mean([tr["ent_p"][t] for t in hits])),
                        "ent_null": float(np.mean([tr["ent_null"][t] for t in hits])),
                        "flipped": int(any(tr["flipped"][t] for t in hits)),
                        "ctx": r["text"][max(0, cst - 35) : min(len(r["text"]), ced + 35)].replace("\n", " "),
                    }
                )
    return recs


def main():
    files = sys.argv[1:] if len(sys.argv) > 1 else [
        "b128_base.jsonl",
        "b128_anti_0.5.jsonl",
        "b128_what_0.5.jsonl",
        "b128_when_0.25.jsonl",
        "b128_when_0.5.jsonl",
        "b128_both_0.5.jsonl",
    ]
    paths = [f if f.startswith("/") else f"{BASE_DIR}/{f}" for f in files]
    sys.argv = ["eval_chair.py"] + paths + ["--out_json", f"{BASE_DIR}/summary_latest.json"]
    ec.main()

    ev = ec.CanonicalCHAIREvaluator(
        _vpo_cfg.SYNONYMS_PATH,
        _vpo_cfg.COCO_GT_SEG,
        _vpo_cfg.MANIFEST_200,
        _vpo_cfg.NLTK_DIR,
    )

    for p in paths:
        cfg = p.split("/")[-1].replace(".jsonl", "")
        if cfg not in ("b128_base", "b128_what_0.5", "b128_when_0.25", "b32_base"):
            continue
        recs = extract_obj_records(ev, p)
        fps = [x for x in recs if x["fp"] == 1]
        tps = [x for x in recs if x["fp"] == 0]
        print(f"\n=== AUROC for detecting FP (n_FP={len(fps)}, n_TP={len(tps)}) on [{cfg}] ===")
        for feat, sign, desc in [
            ("log_p", -1, "low log_p (native confidence)"),
            ("ent_p", +1, "high ent_p (native entropy)"),
            ("log_p_null", +1, "high log_p_null (text prior)"),
            ("delta", -1, "low delta (Visual PMI mean)"),
            ("delta_1st", -1, "low delta_1st (Visual PMI 1st tok)"),
            ("rho", +1, "high rho (late diffusion step)"),
            ("pos", +1, "high pos (late seq position)"),
        ]:
            auc, pval = auroc([sign * x[feat] for x in fps], [sign * x[feat] for x in tps])
            fp_m = np.mean([x[feat] for x in fps])
            tp_m = np.mean([x[feat] for x in tps])
            print(f"  {desc:36s}: AUROC={auc:.3f} (p={pval:.2e}) | FP={fp_m:+.3f} vs TP={tp_m:+.3f}")

        if cfg == "b128_base":
            # Also check correlation between rho and pos
            corr_rp = np.corrcoef([x["rho"] for x in recs], [x["pos"] for x in recs])[0, 1]
            corr_rd = np.corrcoef([x["rho"] for x in recs], [x["delta"] for x in recs])[0, 1]
            corr_pd = np.corrcoef([x["pos"] for x in recs], [x["delta"] for x in recs])[0, 1]
            print(f"  Correlations: r(rho,pos)={corr_rp:.3f} | r(rho,delta)={corr_rd:.3f} | r(pos,delta)={corr_pd:.3f}")
            for half_name, cond in [
                ("first-half pos<0.5", lambda x: x["pos"] < 0.5),
                ("second-half pos>=0.5", lambda x: x["pos"] >= 0.5),
            ]:
                hf = [x for x in fps if cond(x)]
                ht = [x for x in tps if cond(x)]
                if hf and ht:
                    auc_d, p_d = auroc([-x["delta"] for x in hf], [-x["delta"] for x in ht])
                    auc_r, p_r = auroc([x["rho"] for x in hf], [x["rho"] for x in ht])
                    print(
                        f"  [{half_name:20s}] FP={len(hf):2d}/{len(hf)+len(ht):3d} "
                        f"({100*len(hf)/(len(hf)+len(ht)):4.1f}%) | AUC(low delta)={auc_d:.3f} (p={p_d:.2e}) | AUC(high rho)={auc_r:.3f}"
                    )
            print("\n--- Lowest-delta FP objects in b128_base (text-prior driven!) ---")
            for x in sorted(fps, key=lambda z: z["delta"])[:18]:
                fn, w, nd, d, lp, lpn, rh, po, cx = (
                    x["file"], x["word"], x["node"], x["delta"], x["log_p"], x["log_p_null"], x["rho"], x["pos"], x["ctx"]
                )
                print(f"  {fn} | {w:12s}({nd:11s}) | d={d:+5.2f} lp={lp:+5.2f} lpn={lpn:+5.2f} rho={rh:.2f} pos={po:.2f} | ...{cx}...")
            print("\n--- Highest-delta FP objects in b128_base (perception errors / missed GT) ---")
            for x in sorted(fps, key=lambda z: z["delta"], reverse=True)[:10]:
                fn, w, nd, d, lp, lpn, rh, po, cx, gt = (
                    x["file"], x["word"], x["node"], x["delta"], x["log_p"], x["log_p_null"], x["rho"], x["pos"], x["ctx"], x["gt"][:5]
                )
                print(f"  {fn} | {w:12s}({nd:11s}) | d={d:+5.2f} lp={lp:+5.2f} lpn={lpn:+5.2f} rho={rh:.2f} pos={po:.2f} | GT={gt} | ...{cx}...")

        if cfg == "b128_what_0.5":
            fl_fp = sum(x["flipped"] for x in fps)
            fl_tp = sum(x["flipped"] for x in tps)
            print(f"  flipped objects: FP={fl_fp}/{len(fps)} ({100*fl_fp/max(1,len(fps)):.1f}%) vs TP={fl_tp}/{len(tps)} ({100*fl_tp/max(1,len(tps)):.1f}%)")
            print("  Sample flipped FP objects in b128_what_0.5:")
            for x in [z for z in fps if z["flipped"]][:8]:
                fn, w, d, lp, lpn, rh, cx = x["file"], x["word"], x["delta"], x["log_p"], x["log_p_null"], x["rho"], x["ctx"]
                print(f"    {fn} | {w:12s} | d={d:+5.2f} lp={lp:+5.2f} lpn={lpn:+5.2f} rho={rh:.2f} | ...{cx}...")


if __name__ == "__main__":
    main()
