"""Canonical CHAIR evaluator + Token-Level Unmasking Trace TP/FP Diagnostics.

Follows Rohrbach et al. (2018) / LisaAnne/Hallucination chair.py:
- Uses official synonyms.txt (80 MSCOCO categories) & double-word dictionary.
- Ground-truth objects per image = union(COCO val2014 instance annotations,
  objects extracted from the 5 reference MSCOCO val2014 captions).
- Uses WordNetLemmatizer when nltk wordnet is installed, with an exact
  rule-based noun singularizer verified against all COCO synonyms as fallback.
- Aligns every mentioned COCO object span in the generated caption back to
  exact diffusion token unmasking trace statistics (log_p, log_p_null, delta,
  ent_p, ent_null, rho).
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from vpo import config as _vpo_cfg
import argparse
import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

COCO_DOUBLE_WORDS = [
    "motor bike", "motor cycle", "air plane", "traffic light", "street light",
    "traffic signal", "stop light", "fire hydrant", "stop sign", "parking meter",
    "suit case", "sports ball", "baseball bat", "baseball glove", "tennis racket",
    "wine glass", "hot dog", "cell phone", "mobile phone", "teddy bear",
    "hair drier", "potted plant", "bow tie", "laptop computer", "stove top oven",
    "home plate", "train track", "dining table",
]
ANIMAL_WORDS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]
VEHICLE_WORDS = ["jet", "train"]

IRREGULAR_PLURALS = {
    "people": "person", "men": "man", "women": "woman", "children": "child",
    "mice": "mouse", "geese": "goose", "teeth": "tooth", "feet": "foot",
    "knives": "knife", "leaves": "leaf", "loaves": "loaf", "shelves": "shelf",
    "wolves": "wolf", "calves": "calf", "halves": "half", "scarves": "scarf",
    "skis": "ski", "buses": "bus", "glasses": "glass", "benches": "bench",
    "watches": "watch", "dishes": "dish", "boxes": "box", "sandwiches": "sandwich",
    "couches": "couch", "branches": "branch", "brushes": "brush", "churches": "church",
    "tomatoes": "tomato", "potatoes": "potato", "heroes": "hero",
    "babies": "baby", "ladies": "lady", "puppies": "puppy", "kitties": "kitty",
    "ponies": "pony", "berries": "berry", "cherries": "cherry", "pastries": "pastry",
    "skies": "sky", "flies": "fly", "ties": "tie", "pies": "pie",
    "taxis": "taxi", "bicycles": "bicycle", "motorcycles": "motorcycle",
    "airplanes": "airplane", "planes": "plane", "zebras": "zebra",
    "giraffes": "giraffe", "elephants": "elephant", "horses": "horse",
    "oranges": "orange", "apples": "apple", "bananas": "banana",
    "donuts": "donut", "doughnuts": "doughnut", "cakes": "cake",
    "tables": "table", "chairs": "chair", "bottles": "bottle",
    "plates": "plate", "phones": "phone", "laptops": "laptop",
    "suitcases": "suitcase", "umbrellas": "umbrella", "handbags": "handbag",
    "backpacks": "backpack", "skateboards": "skateboard", "surfboards": "surfboard",
    "snowboards": "snowboard", "rackets": "racket", "racquets": "racquet",
    "hydrants": "hydrant", "mirrors": "mirror", "ovens": "oven", "sinks": "sink",
    "toilets": "toilet", "refrigerators": "refrigerator", "fridges": "fridge",
    "microwaves": "microwave", "toasters": "toaster", "vases": "vase",
    "clocks": "clock", "scissors": "scissors", "books": "book", "beds": "bed",
    "boats": "boat", "ships": "ship", "trucks": "truck", "trains": "train",
    "cars": "car", "vans": "van", "bikes": "bike", "dogs": "dog", "cats": "cat",
    "birds": "bird", "cows": "cow", "bears": "bear", "sheep": "sheep",
    "spoons": "spoon", "forks": "fork", "bowls": "bowl", "cups": "cup",
    "mugs": "mug", "pizzas": "pizza", "carrots": "carrot", "plants": "plant",
    "kites": "kite", "gloves": "glove", "bats": "bat", "balls": "ball",
    "remotes": "remote", "keyboards": "keyboard", "tvs": "tv", "televisions": "television",
    "monitors": "monitor", "computers": "computer", "boys": "boy", "girls": "girl",
    "kids": "kid", "guys": "guy", "adults": "adult", "riders": "rider",
    "players": "player", "skiers": "skier", "skaters": "skater", "workers": "worker",
    "passengers": "passenger", "officers": "officer", "policemen": "policeman",
    "drivers": "driver", "bikers": "biker", "cyclists": "cyclist", "bicyclists": "bicyclist",
    "pedestrians": "pedestrian", "spectators": "spectator", "travelers": "traveler",
    "tourists": "tourist", "chefs": "chef", "bakers": "baker", "students": "student",
    "doctors": "doctor", "gentlemen": "gentleman", "cowboys": "cowboy",
    "snowboarders": "snowboarder", "skateboarders": "skateboarder",
    "jets": "jet", "scooters": "scooter", "motorbikes": "motorbike",
    "lights": "light", "signs": "sign", "meters": "meter", "bags": "bag",
    "purses": "purse", "cases": "case", "sofas": "sofa", "seats": "seat",
    "stools": "stool", "desks": "desk", "lamps": "lamp", "pots": "pot",
    "pans": "pan", "driers": "drier", "dryers": "dryer", "toothbrushes": "toothbrush",
    "hairbrushes": "hairbrush", "hotdogs": "hotdog", "burgers": "burger",
    "wineglas": "wine glass", "glas": "glass", "eyeglasses": "eyeglasses",
    "sunglasses": "sunglasses",
}

KEEP_ENDING_S = {
    "bus", "glass", "grass", "dress", "scissors", "pants", "shorts", "jeans",
    "sunglasses", "eyeglasses", "tennis", "mattress", "waitress", "actress",
    "harness", "canvas", "cactus", "citrus", "asparagus", "hummus", "series",
    "species", "lens", "gas", "airbus", "schoolbus", "minibus", "trolleybus",
}


class CanonicalCHAIREvaluator:
    def __init__(self, synonyms_path: str, gt_seg_path: str, manifest_path: str, nltk_dir: Optional[str] = None):
        self.lemmatizer = None
        if nltk_dir and os.path.isdir(nltk_dir):
            try:
                import nltk
                if nltk_dir not in nltk.data.path:
                    nltk.data.path.insert(0, nltk_dir)
                wn = nltk.stem.WordNetLemmatizer()
                _ = wn.lemmatize("dogs", pos="n")
                self.lemmatizer = wn
            except Exception:
                self.lemmatizer = None

        # Load synonyms.txt
        self.mscoco_objects = set()
        self.inverse_synonym_dict = {}
        with open(synonyms_path) as f:
            for line in f:
                syns = [s.strip().lower() for s in line.split(",") if s.strip()]
                if not syns:
                    continue
                canonical = syns[0]
                for s in syns:
                    self.mscoco_objects.add(s)
                    self.inverse_synonym_dict[s] = canonical

        self.double_word_dict = {}
        for dw in COCO_DOUBLE_WORDS:
            self.double_word_dict[dw] = dw
        for a in ANIMAL_WORDS:
            self.double_word_dict[f"baby {a}"] = a
            self.double_word_dict[f"adult {a}"] = a
        for v in VEHICLE_WORDS:
            self.double_word_dict[f"passenger {v}"] = v
        self.double_word_dict["bow tie"] = "tie"
        self.double_word_dict["toilet seat"] = "toilet"
        self.double_word_dict["wine glas"] = "wine glass"
        # Include any multi-word synonym from synonyms.txt
        for s in list(self.mscoco_objects):
            if " " in s and s not in self.double_word_dict:
                self.double_word_dict[s] = s

        # Load instance GT
        seg_map = {}
        with open(gt_seg_path) as f:
            for line in f:
                d = json.loads(line)
                seg_map[d["image"]] = d["objects"]

        # Load manifest (200 images + 5 GT captions each)
        with open(manifest_path) as f:
            manifest = json.load(f)

        self.gt_objects = {}
        for item in manifest:
            fname = item["file_name"]
            objs = set()
            for o in seg_map.get(fname, []):
                o_l = o.lower().strip()
                if o_l in self.inverse_synonym_dict:
                    objs.add(self.inverse_synonym_dict[o_l])
                else:
                    objs.add(o_l)
            for cap in item.get("captions", []):
                _, node_words, _ = self.caption_to_words(cap)
                objs.update(node_words)
            self.gt_objects[fname] = objs

    def singularize(self, w: str) -> str:
        if w in self.mscoco_objects and w not in ("people", "men", "women", "children"):
            return w
        if w in IRREGULAR_PLURALS:
            return IRREGULAR_PLURALS[w]
        if w in KEEP_ENDING_S:
            return w
        if self.lemmatizer is not None:
            lem = self.lemmatizer.lemmatize(w, pos="n")
            if lem in self.mscoco_objects:
                return lem
        if len(w) > 4 and w.endswith("ies"):
            cand = w[:-3] + "y"
            if cand in self.mscoco_objects:
                return cand
        if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes", "zes")):
            cand = w[:-2]
            if cand in self.mscoco_objects:
                return cand
        if len(w) > 3 and w.endswith("ves"):
            for suf in ("f", "fe"):
                cand = w[:-3] + suf
                if cand in self.mscoco_objects:
                    return cand
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            cand = w[:-1]
            if cand in self.mscoco_objects:
                return cand
        return w

    def caption_to_words(self, caption: str) -> Tuple[List[str], List[str], List[Tuple[int, int]]]:
        """Returns (surface_words, canonical_coco_nodes, char_spans_in_caption)."""
        raw_matches = [(m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z]+", caption)]
        sing = [(self.singularize(w), st, ed) for w, st, ed in raw_matches]

        merged = []
        i = 0
        while i < len(sing):
            if i + 1 < len(sing):
                pair = f"{sing[i][0]} {sing[i+1][0]}"
                if pair in self.double_word_dict:
                    merged.append((self.double_word_dict[pair], sing[i][1], sing[i + 1][2]))
                    i += 2
                    continue
            merged.append(sing[i])
            i += 1

        word_set = {w for w, _, _ in merged}
        if "toilet" in word_set and "seat" in word_set:
            merged = [(w, st, ed) for w, st, ed in merged if w != "seat"]

        out_words, out_nodes, out_spans = [], [], []
        for w, st, ed in merged:
            if w in self.mscoco_objects:
                out_words.append(w)
                out_nodes.append(self.inverse_synonym_dict[w])
                out_spans.append((st, ed))
        return out_words, out_nodes, out_spans

    def evaluate_jsonl(self, jsonl_path: str) -> Dict:
        rows = []
        with open(jsonl_path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

        num_caps = len(rows)
        hallucinated_caps = 0
        total_mentioned = 0
        total_hallucinated = 0
        total_gt = 0
        total_recalled = 0
        lengths_words = []
        lengths_tokens = []
        elapsed_list = []
        flip_rates = []
        adj_rep_rates = []
        dist2_rates = []

        # Per-object trace diagnostics: split TP vs FP
        diag = {
            "TP": defaultdict(list),
            "FP": defaultdict(list),
        }
        # All-token trace diagnostics
        all_tok_delta = []
        # Stage bins for object mentions: early [0,1/3), mid [1/3,2/3), late [2/3,1]
        stage_counts = {"early": [0, 0], "mid": [0, 0], "late": [0, 0]}  # [fp, total]
        stage_deltas = {"early": [], "mid": [], "late": []}

        for r in rows:
            fname = r["file_name"]
            text = r["text"]
            gt = self.gt_objects[fname]
            w_list = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)]
            lengths_words.append(len(w_list))
            if len(w_list) >= 2:
                reps = sum(1 for a, b in zip(w_list, w_list[1:]) if a == b)
                adj_rep_rates.append(reps / (len(w_list) - 1))
                bigrams = list(zip(w_list, w_list[1:]))
                dist2_rates.append(len(set(bigrams)) / len(bigrams))
            lengths_tokens.append(r.get("num_tokens", 0))
            if "elapsed_s" in r:
                elapsed_list.append(r["elapsed_s"])

            words, nodes, spans = self.caption_to_words(text)
            # Standard CHAIR counts unique mentions per image? Wait: check official LisaAnne chair.py!
            # Official chair.py iterates over deduplicated `recall` vs raw/unique mentions:
            # chair_orig.py deduplicates node_words per caption ONLY for CHAIR_i? Let's compute BOTH
            # exact unique-per-image (canonical OPERA/VCD) AND raw-occurrence!
            seen_nodes = set()
            unique_items = []
            for w, n, sp in zip(words, nodes, spans):
                if n not in seen_nodes:
                    seen_nodes.add(n)
                    unique_items.append((w, n, sp))

            cap_has_hall = False
            recalled = set()
            for _, n, _ in unique_items:
                total_mentioned += 1
                if n in gt:
                    recalled.add(n)
                else:
                    total_hallucinated += 1
                    cap_has_hall = True
            if cap_has_hall:
                hallucinated_caps += 1
            total_gt += len(gt)
            total_recalled += len(recalled)

            # Align tokens to character spans in `text` for trace diagnostics
            trace = r.get("trace")
            tok_strs = r.get("token_strs")
            if trace is not None and tok_strs is not None:
                all_tok_delta.extend(trace["delta"])
                if "flipped" in trace and len(trace["flipped"]) > 0:
                    flip_rates.append(sum(trace["flipped"]) / len(trace["flipped"]))

                # Build reconstructed char offsets from token_strs (matching stripped text)
                raw_concat = "".join(tok_strs)
                lead_strip = len(raw_concat) - len(raw_concat.lstrip())
                tok_spans = []
                cur = -lead_strip
                for ts in tok_strs:
                    st = cur
                    ed = cur + len(ts)
                    tok_spans.append((st, ed))
                    cur = ed

                for w, n, (cst, ced) in unique_items:
                    # Find overlapping tokens
                    hit_idxs = [
                        ti for ti, (tst, ted) in enumerate(tok_spans)
                        if ted > cst and tst < ced and ti < len(trace["step"]) and trace["step"][ti] >= 0
                    ]
                    if not hit_idxs:
                        continue
                    label = "TP" if n in gt else "FP"
                    # First subword token (usually carries the semantic lemma commitment) & mean
                    fi = hit_idxs[0]
                    rho_m = float(np.mean([trace["rho"][ti] for ti in hit_idxs]))
                    lp_m = float(np.mean([trace["log_p"][ti] for ti in hit_idxs]))
                    lpn_m = float(np.mean([trace["log_p_null"][ti] for ti in hit_idxs]))
                    d_m = float(np.mean([trace["delta"][ti] for ti in hit_idxs]))
                    ent_m = float(np.mean([trace["ent_p"][ti] for ti in hit_idxs]))
                    entn_m = float(np.mean([trace["ent_null"][ti] for ti in hit_idxs]))

                    diag[label]["rho"].append(rho_m)
                    diag[label]["log_p"].append(lp_m)
                    diag[label]["log_p_null"].append(lpn_m)
                    diag[label]["delta"].append(d_m)
                    diag[label]["delta_first"].append(float(trace["delta"][fi]))
                    diag[label]["ent_p"].append(ent_m)
                    diag[label]["ent_null"].append(entn_m)

                    if rho_m < 1.0 / 3.0:
                        sb = "early"
                    elif rho_m < 2.0 / 3.0:
                        sb = "mid"
                    else:
                        sb = "late"
                    stage_counts[sb][1] += 1
                    if label == "FP":
                        stage_counts[sb][0] += 1
                    stage_deltas[sb].append(d_m)

        # Also check raw-occurrence CHAIR_I just for full transparency
        raw_total = 0
        raw_hall = 0
        for r in rows:
            gt = self.gt_objects[r["file_name"]]
            _, nodes, _ = self.caption_to_words(r["text"])
            for n in nodes:
                raw_total += 1
                if n not in gt:
                    raw_hall += 1

        def summarize_diag(bucket):
            out = {"n": len(bucket["delta"])}
            for k in ["log_p", "log_p_null", "delta", "delta_first", "rho", "ent_p", "ent_null"]:
                arr = bucket[k]
                out[k] = round(float(np.mean(arr)), 4) if arr else None
                out[f"{k}_med"] = round(float(np.median(arr)), 4) if arr else None
            return out

        stage_summary = {}
        for sb in ["early", "mid", "late"]:
            fp, tot = stage_counts[sb]
            stage_summary[sb] = {
                "total": tot,
                "fp": fp,
                "fp_rate": round(100.0 * fp / tot, 2) if tot else None,
                "mean_delta": round(float(np.mean(stage_deltas[sb])), 4) if stage_deltas[sb] else None,
            }

        return {
            "file": os.path.basename(jsonl_path),
            "n_images": num_caps,
            "CHAIR_S": round(100.0 * hallucinated_caps / max(1, num_caps), 2),
            "CHAIR_I": round(100.0 * total_hallucinated / max(1, total_mentioned), 2),
            "CHAIR_I_raw": round(100.0 * raw_hall / max(1, raw_total), 2),
            "Recall": round(100.0 * total_recalled / max(1, total_gt), 2),
            "Avg_Words": round(float(np.mean(lengths_words)), 1) if lengths_words else 0.0,
            "Avg_Tokens": round(float(np.mean(lengths_tokens)), 1) if lengths_tokens else 0.0,
            "Avg_Obj_Per_Img": round(total_mentioned / max(1, num_caps), 2),
            "TP_count": total_mentioned - total_hallucinated,
            "FP_count": total_hallucinated,
            "Avg_Time_s": round(float(np.mean(elapsed_list)), 2) if elapsed_list else 0.0,
            "Flip_Rate_pct": round(100.0 * float(np.mean(flip_rates)), 2) if flip_rates else 0.0,
            "Adj_Rep_pct": round(100.0 * float(np.mean(adj_rep_rates)), 2) if adj_rep_rates else 0.0,
            "Dist2_pct": round(100.0 * float(np.mean(dist2_rates)), 1) if dist2_rates else 0.0,
            "diag_TP": summarize_diag(diag["TP"]),
            "diag_FP": summarize_diag(diag["FP"]),
            "stage_bins": stage_summary,
            "using_wordnet": self.lemmatizer is not None,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--synonyms", default=_vpo_cfg.SYNONYMS_PATH)
    ap.add_argument("--gt_seg", default=_vpo_cfg.COCO_GT_SEG)
    ap.add_argument("--manifest", default=_vpo_cfg.MANIFEST_200)
    ap.add_argument("--nltk_dir", default=_vpo_cfg.NLTK_DIR)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    ev = CanonicalCHAIREvaluator(args.synonyms, args.gt_seg, args.manifest, args.nltk_dir)
    print(f"WordNet active: {ev.lemmatizer is not None} | Loaded GT for {len(ev.gt_objects)} images\n")

    header = f"{'Experiment':22s} | {'N':>3s} | {'CHAIR_S':>7s} | {'CHAIR_I':>7s} | {'CI_raw':>6s} | {'Recall':>6s} | {'Words':>5s} | {'Obj/I':>5s} | {'TP/FP':>9s} | {'Rep%':>4s} | {'D2%':>4s} | {'Flip%':>5s} | {'s/im':>4s}"
    print(header)
    print("-" * len(header))
    summaries = []
    for p in args.files:
        s = ev.evaluate_jsonl(p)
        summaries.append(s)
        name = s["file"].replace(".jsonl", "")
        print(
            f"{name:22s} | {s['n_images']:3d} | {s['CHAIR_S']:7.2f} | {s['CHAIR_I']:7.2f} | "
            f"{s['CHAIR_I_raw']:6.2f} | {s['Recall']:6.2f} | {s['Avg_Words']:5.1f} | "
            f"{s['Avg_Obj_Per_Img']:5.2f} | {s['TP_count']:4d}/{s['FP_count']:<4d} | "
            f"{s['Adj_Rep_pct']:4.2f} | {s['Dist2_pct']:4.1f} | {s['Flip_Rate_pct']:5.1f} | {s['Avg_Time_s']:4.1f}"
        )

    print("\n=== Token-Level Unmasking Trace Diagnostics (TP vs FP COCO Objects) ===")
    for s in summaries:
        tp, fp = s["diag_TP"], s["diag_FP"]
        if tp["n"] == 0:
            continue
        name = s["file"].replace(".jsonl", "")
        print(f"\n[{name}]")
        print(f"  TP (n={tp['n']:4d}): log_p={tp['log_p']:+.4f}  log_p_null={tp['log_p_null']:+.4f}  delta={tp['delta']:+.4f} (med {tp['delta_med']:+.4f}, 1st {tp['delta_first']:+.4f})  rho={tp['rho']:.3f}  ent_p={tp['ent_p']:.3f}  ent_null={tp['ent_null']:.3f}")
        if fp["n"] > 0:
            print(f"  FP (n={fp['n']:4d}): log_p={fp['log_p']:+.4f}  log_p_null={fp['log_p_null']:+.4f}  delta={fp['delta']:+.4f} (med {fp['delta_med']:+.4f}, 1st {fp['delta_first']:+.4f})  rho={fp['rho']:.3f}  ent_p={fp['ent_p']:.3f}  ent_null={fp['ent_null']:.3f}")
        sb = s["stage_bins"]
        print(
            f"  Stage FP%: early={sb['early']['fp_rate']}% (n={sb['early']['total']}, d={sb['early']['mean_delta']}) | "
            f"mid={sb['mid']['fp_rate']}% (n={sb['mid']['total']}, d={sb['mid']['mean_delta']}) | "
            f"late={sb['late']['fp_rate']}% (n={sb['late']['total']}, d={sb['late']['mean_delta']})"
        )

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summaries, f, indent=2)
        print(f"\nSaved summary to {args.out_json}")


if __name__ == "__main__":
    main()
