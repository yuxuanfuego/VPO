"""Reusable CHAIR + Paired Statistical Test (McNemar + 10k Bootstrap) evaluator."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from vpo import config as _vpo_cfg
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(_vpo_cfg.REPO_ROOT / "eval"))
from eval.eval_chair import CanonicalCHAIREvaluator as CHAIREvaluator


def paired_tests(ev: CHAIREvaluator, path_a: str, path_b: str, allow_set: set, n_boot: int = 10000):
    def get_map(p):
        rows = {}
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                fn = r["file_name"]
                if fn in allow_set:
                    rows[fn] = r
        return rows

    ma, mb = get_map(path_a), get_map(path_b)
    common = sorted(set(ma.keys()) & set(mb.keys()))
    if not common:
        return {}

    sa_hal, sb_hal = [], []
    sa_tp, sa_fp, sa_gt = [], [], []
    sb_tp, sb_fp, sb_gt = [], [], []

    for fn in common:
        gt = ev.gt_objects[fn]
        _, nw_a, _ = ev.caption_to_words(ma[fn]["text"])
        _, nw_b, _ = ev.caption_to_words(mb[fn]["text"])
        set_a = set(nw_a)
        set_b = set(nw_b)
        tp_a = len(set_a & gt)
        fp_a = len(set_a - gt)
        tp_b = len(set_b & gt)
        fp_b = len(set_b - gt)
        sa_hal.append(1 if fp_a > 0 else 0)
        sb_hal.append(1 if fp_b > 0 else 0)
        sa_tp.append(tp_a)
        sa_fp.append(fp_a)
        sa_gt.append(len(gt))
        sb_tp.append(tp_b)
        sb_fp.append(fp_b)
        sb_gt.append(len(gt))

    sa_hal = np.array(sa_hal)
    sb_hal = np.array(sb_hal)
    sa_tp, sa_fp, sa_gt = np.array(sa_tp), np.array(sa_fp), np.array(sa_gt)
    sb_tp, sb_fp, sb_gt = np.array(sb_tp), np.array(sb_fp), np.array(sb_gt)

    # McNemar exact two-sided test on CHAIR_S (b wins: A hal=1, B hal=0; a wins: A hal=0, B hal=1)
    wins_b = int(((sa_hal == 1) & (sb_hal == 0)).sum())
    wins_a = int(((sa_hal == 0) & (sb_hal == 1)).sum())
    p_mcnemar = float(binomtest(min(wins_a, wins_b), wins_a + wins_b, 0.5).pvalue) if (wins_a + wins_b) > 0 else 1.0

    # Paired bootstrap (10,000 resamples) for CHAIR_I and F1
    rng = np.random.default_rng(42)
    n = len(common)
    idx = rng.integers(0, n, size=(n_boot, n))

    def metrics_from_idx(tp, fp, gt):
        stp = tp[idx].sum(axis=1)
        sfp = fp[idx].sum(axis=1)
        sgt = gt[idx].sum(axis=1)
        ci = 100.0 * sfp / np.maximum(1, stp + sfp)
        prec = 100.0 - ci
        rec = 100.0 * stp / np.maximum(1, sgt)
        f1 = 2.0 * prec * rec / np.maximum(1e-9, prec + rec)
        return ci, rec, f1

    ci_a, rec_a, f1_a = metrics_from_idx(sa_tp, sa_fp, sa_gt)
    ci_b, rec_b, f1_b = metrics_from_idx(sb_tp, sb_fp, sb_gt)
    d_ci = ci_b - ci_a
    d_f1 = f1_b - f1_a
    p_ci = float(2.0 * min((d_ci >= 0).mean(), (d_ci <= 0).mean()))
    p_f1 = float(2.0 * min((d_f1 >= 0).mean(), (d_f1 <= 0).mean()))
    return {
        "N": n,
        "wins_b": wins_b,
        "wins_a": wins_a,
        "p_mcnemar_CS": round(p_mcnemar, 4),
        "dCS": round(float(100.0 * (sb_hal.mean() - sa_hal.mean())), 2),
        "p_boot_CI": round(p_ci, 4),
        "p_boot_F1": round(p_f1, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--files", nargs="+", required=True, help="name=path pairs or paths")
    ap.add_argument("--pairs", nargs="*", default=[], help="nameA:nameB paired test specs")
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    ev = CHAIREvaluator(
        synonyms_path=_vpo_cfg.SYNONYMS_PATH,
        gt_seg_path=_vpo_cfg.COCO_GT_SEG,
        manifest_path=args.manifest,
        nltk_dir=_vpo_cfg.NLTK_DIR,
    )
    allow = set(it["file_name"] for it in json.load(open(args.manifest)))

    entries = []
    for spec in args.files:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = os.path.splitext(os.path.basename(path))[0]
        entries.append((name, path))

    hdr = "%-22s | %3s | %6s | %6s | %5s | %6s | %6s | %5s | %9s | %5s | %5s | %4s" % (
        "Config", "N", "CS", "CI", "CIr", "Rec", "F1", "Wds", "TP/FP", "Rep%", "D2%", "s/im"
    )
    print(hdr)
    print("-" * len(hdr))

    summary = {}
    name_to_path = {}
    for name, path in entries:
        if not os.path.exists(path):
            print("%-22s | MISSING: %s" % (name, path))
            continue
        name_to_path[name] = path
        tmp = os.path.join(os.environ.get("TMPDIR", _vpo_cfg.TMP_DIR), "evalsuite_%s.jsonl" % name.replace("/", "_"))
        with open(tmp, "w") as fw:
            for l in open(path):
                if l.strip():
                    r = json.loads(l)
                    if r["file_name"] in allow:
                        fw.write(l)
        s = ev.evaluate_jsonl(tmp)
        p = 100.0 - s["CHAIR_I"]
        rec = s["Recall"]
        f1 = 2.0 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
        s["Precision"] = round(p, 2)
        s["F1"] = round(f1, 2)
        summary[name] = s
        tpfp = "%4d/%-4d" % (s["TP_count"], s["FP_count"])
        print("%-22s | %3d | %6.2f | %6.2f | %5.2f | %6.2f | %6.2f | %5.1f | %9s | %5.2f | %5.1f | %4.1f" % (
            name, s["n_images"], s["CHAIR_S"], s["CHAIR_I"], s["CHAIR_I_raw"],
            rec, f1, s["Avg_Words"], tpfp, s["Adj_Rep_pct"], s["Dist2_pct"], s["Avg_Time_s"]
        ))

    pair_results = {}
    if args.pairs:
        print("\n=== Paired Statistical Tests (McNemar on CS, 10k Bootstrap on CI & F1) ===")
        for spec in args.pairs:
            a, b = spec.split(":", 1)
            if a in name_to_path and b in name_to_path:
                pt = paired_tests(ev, name_to_path[a], name_to_path[b], allow)
                pair_results[spec] = pt
                print("  %-20s -> %-20s | N=%3d | dCS=%+5.2f (W/L=%2d/%-2d, p_McN=%.4f) | p_CI=%.4f | p_F1=%.4f" % (
                    a, b, pt["N"], pt["dCS"], pt["wins_b"], pt["wins_a"],
                    pt["p_mcnemar_CS"], pt["p_boot_CI"], pt["p_boot_F1"]
                ))

    if args.out_json:
        with open(args.out_json, "w") as fw:
            json.dump({"summary": summary, "pairs": pair_results}, fw, indent=2)


if __name__ == "__main__":
    main()
