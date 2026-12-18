"""Exact per-image AMBER-Generative (N=1,004) evaluator + 10k paired bootstrap p-values
& marginal object precision (run with 100% bit-exact vs AMBER/inference.py).
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from vpo import config as _vpo_cfg
import json
import os
import warnings

import nltk
import numpy as np
import spacy
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings("ignore")
nlp = spacy.load("en_core_web_lg")

AMBER_DIR = _vpo_cfg.AMBER_DIR
RES_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_amber")
OUT_JSON = f"{RES_DIR}/summary_amber_bootstrap.json"


def check_synonyms_word(word1, word2, sim_thresh=0.8, cache={}):
    key = (word1, word2) if word1 <= word2 else (word2, word1)
    if key not in cache:
        cache[key] = nlp(word1).similarity(nlp(word2)) > sim_thresh
    return cache[key]


def extract_nouns(text, lemmatizer):
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    return [lemmatizer.lemmatize(w) for w, pos in tagged if pos.startswith("NN")]


def eval_per_image(json_path, association, hallucination_words_set, global_safe_set, ground_truth):
    lemmatizer = WordNetLemmatizer()
    data = json.load(open(json_path, encoding="utf-8"))
    rows = []
    for item in data:
        qid = item["id"]
        gt = ground_truth[qid - 1]
        if gt["type"] != "generative":
            continue
        nouns = extract_nouns(item["response"], lemmatizer)
        after_nouns = [n for n in nouns if n in hallucination_words_set]

        safe_words, safe_list = [], []
        for idx, word in enumerate(gt["truth"]):
            safe_words += association[word]
            safe_list += [idx] * len(association[word])
        ha_words, ha_list = [], []
        for idx, word in enumerate(gt["hallu"]):
            ha_words += association[word]
            ha_list += [idx] * len(association[word])

        safe_words += gt["truth"]
        safe_len = len(gt["truth"])
        safe_list += [0] * safe_len
        safe_flag_list = [0] * len(after_nouns)

        ha_words += gt["hallu"]
        ha_len = len(gt["hallu"])
        ha_list += [0] * ha_len

        for idx, noun in enumerate(after_nouns):
            if noun in global_safe_set:
                continue
            if noun in safe_words:
                for j in range(len(safe_words)):
                    if noun == safe_words[j]:
                        if j < (len(safe_list) - safe_len):
                            safe_list[safe_list[j] + len(safe_list) - safe_len] = 1
                        else:
                            safe_list[j] = 1
                        break
                continue
            if noun in ha_words:
                for j in range(len(ha_words)):
                    if noun == ha_words[j]:
                        if j < (len(ha_list) - ha_len):
                            ha_list[ha_list[j] + len(ha_list) - ha_len] = 1
                        else:
                            ha_list[j] = 1
                        break
            for j, cw in enumerate(ha_words):
                if check_synonyms_word(noun, cw):
                    if j < (len(ha_list) - ha_len):
                        ha_list[ha_list[j] + len(ha_list) - ha_len] = 1
                    else:
                        ha_list[j] = 1
                    break
            flag = False
            for j, cw in enumerate(safe_words):
                if check_synonyms_word(noun, cw):
                    flag = True
                    if j < (len(safe_list) - safe_len):
                        safe_list[safe_list[j] + len(safe_list) - safe_len] = 1
                    else:
                        safe_list[j] = 1
                    break
            if flag:
                continue
            safe_flag_list[idx] = 1

        rows.append((
            int(sum(safe_flag_list)),        # fp mentions
            int(len(safe_flag_list)),        # total mentions
            int(sum(safe_list[-safe_len:])), # covered gt
            int(safe_len),                   # total gt
            int(sum(ha_list[-ha_len:])),     # cog hits
            int(ha_len),                     # total cog
            int(sum(safe_flag_list) > 0),    # hal flag
        ))
    return np.asarray(rows, dtype=np.float64)


def metrics_from_arr(arr):
    fp, tot, cov, gt, cog, cog_n, hal = arr.sum(axis=0)
    ch = 100.0 * fp / max(1.0, tot)
    cv = 100.0 * cov / max(1.0, gt)
    hl = 100.0 * hal / len(arr)
    cg = 100.0 * cog / max(1.0, cog_n)
    pr = 100.0 - ch
    f1 = 2.0 * pr * cv / max(1e-9, pr + cv)
    return {
        "CH": round(ch, 2),
        "Cov": round(cv, 2),
        "Hal": round(hl, 2),
        "Cog": round(cg, 2),
        "F1": round(f1, 2),
        "FP_tot": int(fp),
        "Mentions_tot": int(tot),
        "Mentions_per_img": round(tot / len(arr), 2),
        "TP_mentions": int(tot - fp),
        "Covered_GT": int(cov),
    }


def paired_bootstrap(arr_a, arr_b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(arr_a)
    idx = rng.integers(0, n, size=(n_boot, n))

    def batch_stats(arr):
        s = arr[idx].sum(axis=1)  # [B, 7]
        ch = 100.0 * s[:, 0] / np.maximum(1.0, s[:, 1])
        cv = 100.0 * s[:, 2] / np.maximum(1.0, s[:, 3])
        pr = 100.0 - ch
        f1 = 2.0 * pr * cv / np.maximum(1e-9, pr + cv)
        return ch, cv, f1

    ch_a, cv_a, f1_a = batch_stats(arr_a)
    ch_b, cv_b, f1_b = batch_stats(arr_b)

    def p_two(d):
        return round(min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean()))), 5)

    ma, mb = metrics_from_arr(arr_a), metrics_from_arr(arr_b)
    d_tot = mb["Mentions_tot"] - ma["Mentions_tot"]
    d_fp = mb["FP_tot"] - ma["FP_tot"]
    marg_prec = round(100.0 * (1.0 - d_fp / d_tot), 1) if d_tot > 0 else None
    return {
        "d_CH": round(mb["CH"] - ma["CH"], 2), "p_CH": p_two(ch_b - ch_a),
        "d_Cov": round(mb["Cov"] - ma["Cov"], 2), "p_Cov": p_two(cv_b - cv_a),
        "d_F1": round(mb["F1"] - ma["F1"], 2), "p_F1": p_two(f1_b - f1_a),
        "d_mentions": int(d_tot), "d_fp": int(d_fp), "marginal_prec_pct": marg_prec,
    }


def main():
    association = json.load(open(f"{AMBER_DIR}/data/relation.json", encoding="utf-8"))
    hallu_set = set()
    for w1, ws in association.items():
        hallu_set.add(w1)
        hallu_set.update(ws)
    safe_set = {l.strip() for l in open(f"{AMBER_DIR}/data/safe_words.txt", encoding="utf-8") if l.strip()}
    gt = json.load(open(f"{AMBER_DIR}/data/annotations.json", encoding="utf-8"))

    cfgs = [
        "amber_base", "amber_what_0.5", "amber_vrcd", "amber_vigor",
        "amber_vrcd_vpo_0.25", "amber_vpo_0.25", "amber_vpo_0.35",
        "amber_base_exact", "amber_vpo_0.25_exact",
    ]
    arrs, stats = {}, {}
    for c in cfgs:
        arr = eval_per_image(f"{RES_DIR}/{c}.json", association, hallu_set, safe_set, gt)
        arrs[c] = arr
        stats[c] = metrics_from_arr(arr)
        print(f"AMBER {c:22s}: {stats[c]}", flush=True)

    pairs = {}
    for a, b in [
        ("amber_base", "amber_vpo_0.25"),
        ("amber_base", "amber_vpo_0.35"),
        ("amber_base", "amber_vrcd_vpo_0.25"),
        ("amber_base", "amber_vigor"),
        ("amber_vrcd", "amber_vrcd_vpo_0.25"),
        ("amber_base_exact", "amber_vpo_0.25_exact"),
        ("amber_base_exact", "amber_vpo_0.35"),
    ]:
        pairs[f"{a}_vs_{b}"] = paired_bootstrap(arrs[a], arrs[b])
        print(f"BOOT {a} vs {b}: {pairs[f'{a}_vs_{b}']}", flush=True)

    with open(OUT_JSON, "w") as fw:
        json.dump({"stats": stats, "pairs": pairs}, fw, indent=2)
    print(f"SAVED {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
