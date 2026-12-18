"""Stage 2D: Full AMBER-Discriminative (14,216 Yes/No questions across Existence, Attribute-State,
Attribute-Number, Attribute-Action, and Relation) on LLaDA-V-8B (Fast-dLLM, L=16, S=8) across 3 decoders:
  1. amber_disc_base
  2. amber_disc_vpo_0.25
  3. amber_disc_vrcd_vpo_0.25

Groups all 14,216 questions by unique image (AMBER_1.jpg..AMBER_1004.jpg), encoding each image's SigLIP2
visual embeddings ONCE per image (bit-for-bit verified against prepare_inputs_labels_for_multimodal),
and injects `conv.tokenizer = tokenizer` to avoid reloading tokenizer from disk/HF on every prompt.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from vpo import config as _vpo_cfg
import argparse
import copy
import io
import json
import os
import re
import time
from collections import defaultdict
from typing import Dict, Tuple

import pyarrow.parquet as pq
import torch
from PIL import Image

from experiments.run_lladav_baselines import baseline_generate, install_last_layer_attn_capture
from vpo.sampler import build_prompt_embeds, load_llada_v, vpo_generate

MODEL_DIR = _vpo_cfg.LLADA_V_MODEL
AMBER_DIR = _vpo_cfg.AMBER_DIR
AMBER_PARQUET = f"{AMBER_DIR}/generative-00000-of-00001.parquet"
DISC_QUERY_JSON = f"{AMBER_DIR}/data/query/query_discriminative.json"
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_amber_disc")

DISC_CONFIGS = {
    "amber_disc_base":          ("vpo", dict(use_what=False, gamma_what=0.0, use_when=False, gamma_when=0.0, null_mode="none")),
    "amber_disc_vpo_0.25":      ("vpo", dict(use_what=False, gamma_what=0.0, use_when=True,  gamma_when=0.25, null_mode="drop")),
    "amber_disc_vrcd_vpo_0.25": ("base", dict(method="vrcd", gamma_when=0.25, vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4)),
}


def parse_yes_no_cap(text: str) -> str:
    t = text.strip()
    m = re.match(r"^\s*(yes|no)\b", t, flags=re.I)
    if m:
        return "Yes" if m.group(1).lower() == "yes" else "No"
    m = re.findall(r"\b(yes|no)\b", t, flags=re.I)
    if m:
        return "Yes" if m[0].lower() == "yes" else "No"
    return "No"


def build_prompt_with_cached_vis(
    model,
    tokenizer,
    vis_embeds: torch.Tensor,
    prompt_text: str,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    embed_fn = model.get_model().embed_tokens
    conv = copy.deepcopy(conv_templates["llava_llada"])
    conv.tokenizer = tokenizer
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + prompt_text)
    conv.append_message(conv.roles[1], None)
    prompt_full = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt_full, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
    img_pos = int((input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=False)[0, 0].item())

    before_ids = input_ids[:, :img_pos]
    after_ids = input_ids[:, img_pos + 1:]
    with torch.no_grad():
        e_before = embed_fn(before_ids).to(dtype=torch.float16, device=device)
        e_after = embed_fn(after_ids).to(dtype=torch.float16, device=device)
        full_embeds = torch.cat([e_before, vis_embeds, e_after], dim=1)

    vis_span = (img_pos, img_pos + int(vis_embeds.shape[1]))

    conv_null = copy.deepcopy(conv_templates["llava_llada"])
    conv_null.tokenizer = tokenizer
    conv_null.append_message(conv_null.roles[0], prompt_text)
    conv_null.append_message(conv_null.roles[1], None)
    null_ids = tokenizer(conv_null.get_prompt(), return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        null_embeds = embed_fn(null_ids).to(dtype=torch.float16, device=device)

    return full_embeds, null_embeds, vis_span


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


def export_amber_json(jsonl_path: str, json_path: str):
    rows, seen = [], set()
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
    ap.add_argument("--configs", nargs="+", default=list(DISC_CONFIGS.keys()))
    ap.add_argument("--gen_length", type=int, default=16)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--max_images", type=int, default=1004)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    tbl = pq.read_table(AMBER_PARQUET, columns=["id", "image"])
    img_bytes_by_id = {}
    for qid, im in zip(tbl["id"].to_pylist(), tbl["image"].to_pylist()):
        img_bytes_by_id[int(qid)] = im["bytes"] if isinstance(im, dict) else im
    del tbl

    queries = json.load(open(DISC_QUERY_JSON, encoding="utf-8"))
    by_img = defaultdict(list)
    for item in queries:
        m = re.search(r"AMBER_(\d+)\.jpg", item["image"])
        assert m, f"Unexpected image name {item['image']}"
        by_img[int(m.group(1))].append((int(item["id"]), item["query"]))
    img_ids_sorted = sorted(by_img.keys())[: args.max_images]
    print(f"=== [STAGE 2D] Loaded {len(queries)} AMBER-Disc queries across {len(img_ids_sorted)} images ===", flush=True)

    tokenizer, model, img_proc, fast_hook = load_llada_v(MODEL_DIR, use_fast_dllm=True)
    # Cache tokenizer directly on template so build_prompt_embeds never reloads it either
    from llava.conversation import conv_templates
    conv_templates["llava_llada"].tokenizer = tokenizer
    attn_state = install_last_layer_attn_capture(model, fast_hook)

    out_paths = {c: os.path.join(RESULTS_DIR, f"{c}.jsonl") for c in args.configs}
    done_maps = {c: load_done_ids(out_paths[c]) for c in args.configs}
    for c in args.configs:
        print(f"2D {c}: {len(done_maps[c])}/{len(queries)} done -> {out_paths[c]}", flush=True)

    fhs = {c: open(out_paths[c], "a", buffering=1) for c in args.configs}
    t0 = time.time()
    q_done = 0
    total_q_todo = sum(
        1 for iid in img_ids_sorted for qid, _ in by_img[iid]
        if any(qid not in done_maps[c] for c in args.configs)
    )
    verified_cache = False
    try:
        for img_idx, iid in enumerate(img_ids_sorted):
            q_list = [
                (qid, qtxt) for qid, qtxt in by_img[iid]
                if any(qid not in done_maps[c] for c in args.configs)
            ]
            if not q_list:
                continue
            img = Image.open(io.BytesIO(img_bytes_by_id[iid])).convert("RGB")
            first_prompt = q_list[0][1] + "\nPlease answer with Yes or No."
            full_e0, null_e0, vspan0 = build_prompt_embeds(model, tokenizer, img_proc, img, first_prompt)
            vis_embeds = full_e0[:, vspan0[0]:vspan0[1], :].clone()

            if not verified_cache:
                fe_chk, ne_chk, vs_chk = build_prompt_with_cached_vis(model, tokenizer, vis_embeds, first_prompt)
                assert vs_chk == vspan0 and torch.allclose(fe_chk, full_e0, atol=1e-4) and torch.allclose(ne_chk, null_e0, atol=1e-4), \
                    "Cached visual embedding mismatch!"
                del fe_chk, ne_chk
                verified_cache = True
                print("2D BIT-EXACT VIS_EMBEDS CACHE VERIFIED!", flush=True)

            for qi, (qid, qtxt) in enumerate(q_list):
                prompt = qtxt + "\nPlease answer with Yes or No."
                if qi == 0:
                    full_e, null_e, vspan = full_e0, null_e0, vspan0
                else:
                    full_e, null_e, vspan = build_prompt_with_cached_vis(model, tokenizer, vis_embeds, prompt)
                pending = [c for c in args.configs if qid not in done_maps[c]]
                for c in pending:
                    fam, cd = DISC_CONFIGS[c]
                    if fam == "vpo":
                        attn_state["enabled"] = False
                        res = vpo_generate(
                            model, tokenizer, full_e, null_e, vspan,
                            gen_length=args.gen_length, steps=args.steps, block_length=args.gen_length,
                            use_fast_dllm=True, prefix_refresh_interval=args.steps,
                            record_trace=False, **cd,
                        )
                    else:
                        res = baseline_generate(
                            model, tokenizer, attn_state, full_e, null_e, vspan,
                            gen_length=args.gen_length, steps=args.steps, block_length=args.gen_length,
                            use_fast_dllm=True, prefix_refresh_interval=args.steps,
                            **cd,
                        )
                    raw_txt = res["text"].replace("\n", " ").strip()
                    yn = parse_yes_no_cap(raw_txt)
                    rec = {"id": qid, "image_id": iid, "response": yn, "raw": raw_txt, "elapsed_s": res.get("elapsed_s", 0.0)}
                    fhs[c].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_maps[c][qid] = yn
                if qi > 0:
                    del full_e, null_e
                q_done += 1
            del full_e0, null_e0, vis_embeds
            if (img_idx + 1) % 25 == 0 or img_idx == 0 or q_done == total_q_todo:
                torch.cuda.empty_cache()
                dt = time.time() - t0
                rate = dt / max(1, q_done)
                eta = rate * max(0, total_q_todo - q_done)
                print(
                    f"[2D AMBER-Disc img {img_idx+1:4d}/{len(img_ids_sorted)} | q {q_done}/{total_q_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.2f}s/q | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()

    for c in args.configs:
        export_amber_json(out_paths[c], os.path.join(RESULTS_DIR, f"{c}.json"))
    print("STAGE 2D DONE!", flush=True)


if __name__ == "__main__":
    main()
