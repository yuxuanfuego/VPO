"""Resumable CHAIR runner for Gen-Verse/MMaDA-8B-MixCoT (discrete VQ visual tokens).

Uses MAGVIT-v2 discrete visual tokenization (512x512 -> 1024 discrete image tokens)
and exact full bidirectional attention (no KV cache) with our exact same unified
Bayesian Visual-PMI rule:
    Delta_i(w) = log p(w | V, q, y^(t)) - log p(w | q, y^(t))
    ell_i(w)   = log p(w | V, q, y^(t)) + gamma * Delta_i(w)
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
import math
import os
import sys
import time
import warnings

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

warnings.filterwarnings("ignore")

MMADA_REPO = _vpo_cfg.MMADA_REPO
if MMADA_REPO not in sys.path:
    sys.path.insert(0, MMADA_REPO)

from models import MAGVITv2, MMadaModelLM
from training.prompting_utils import UniversalPrompting
from training.utils import image_transform

MODEL_DIR = _vpo_cfg.MMADA_MODEL
VQ_DIR = _vpo_cfg.MAGVIT_MODEL
PARQUET = _vpo_cfg.COCO_PARQUET
MANIFEST = _vpo_cfg.MANIFEST_200
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_mmada")
PROMPT = "Describe this image in detail."
MASK_ID = 126336
FORBIDDEN = [126081, 126080, 126346, 126347]

PRESET_CONFIGS = {
    "mmada_base":      dict(use_what=False, gamma_what=0.0,  use_when=False, gamma_when=0.0),
    "mmada_anti_0.5":  dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=-0.5),
    "mmada_what_0.5":  dict(use_what=True,  gamma_what=0.5,  use_when=False, gamma_when=0.0),
    "mmada_when_0.25": dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.25),
    "mmada_when_0.35": dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.35),
    "mmada_both_0.25": dict(use_what=True,  gamma_what=0.25, use_when=True,  gamma_when=0.25),
}


def _get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    rem = mask_num % steps
    nt = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        nt[i, : rem[i]] += 1
    return nt


@torch.no_grad()
def mmada_vpo_generate(
    model,
    tokenizer,
    full_ids: torch.Tensor,
    null_ids: torch.Tensor,
    gen_length: int = 128,
    steps: int = 64,
    block_length: int = 128,
    use_what: bool = False,
    gamma_what: float = 0.0,
    use_when: bool = False,
    gamma_when: float = 0.0,
    beta: float = 0.1,
    record_trace: bool = True,
    allow_eos: bool = False,
):
    t0 = time.time()
    device = full_ids.device
    p_len = full_ids.shape[1]
    n_len = null_ids.shape[1]
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks
    forbidden_ids = [126080, 126346, 126347] if allow_eos else FORBIDDEN

    x_full = torch.full((1, p_len + gen_length), MASK_ID, dtype=torch.long, device=device)
    x_full[:, :p_len] = full_ids
    need_null = use_what or use_when or record_trace
    if need_null:
        x_null = torch.full((1, n_len + gen_length), MASK_ID, dtype=torch.long, device=device)
        x_null[:, :n_len] = null_ids

    vocab_text_cap = len(tokenizer)  # only restrict? No, allow full model logits but mask forbidden text specials
    log_beta = math.log(beta) if beta > 0 else -1e9
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if not isinstance(eot_id, int) or eot_id < 0:
        eot_id = 126348

    trace_step = [-1] * gen_length
    trace_rho = [0.0] * gen_length
    trace_log_p = [0.0] * gen_length
    trace_log_p_null = [0.0] * gen_length
    trace_delta = [0.0] * gen_length
    trace_ent_p = [0.0] * gen_length
    trace_ent_null = [0.0] * gen_length
    trace_score = [0.0] * gen_length
    trace_x0_orig = [-1] * gen_length

    gstep = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for b in range(num_blocks):
            bs = b * block_length
            be = (b + 1) * block_length
            blk_mask_init = x_full[:, p_len + bs : p_len + be] == MASK_ID
            nt = _get_num_transfer_tokens(blk_mask_init, steps_per_block)
            for s in range(steps_per_block):
                cur_mask = x_full[0, p_len + bs : p_len + be] == MASK_ID
                if not cur_mask.any():
                    break
                logits_blk = model(x_full).logits[0, p_len + bs : p_len + be, :].float()
                for tid in forbidden_ids:
                    logits_blk[:, tid] = torch.where(cur_mask, -float("inf"), logits_blk[:, tid])
                # Prevent discrete VQ image tokens from being generated during text MMU
                if logits_blk.shape[-1] > vocab_text_cap:
                    logits_blk[:, vocab_text_cap:] = torch.where(cur_mask.unsqueeze(-1), -float("inf"), logits_blk[:, vocab_text_cap:])
                log_p = F.log_softmax(logits_blk, dim=-1)

                if need_null:
                    null_blk = model(x_null).logits[0, n_len + bs : n_len + be, :].float()
                    for tid in forbidden_ids:
                        null_blk[:, tid] = torch.where(cur_mask, -float("inf"), null_blk[:, tid])
                    if null_blk.shape[-1] > vocab_text_cap:
                        null_blk[:, vocab_text_cap:] = torch.where(cur_mask.unsqueeze(-1), -float("inf"), null_blk[:, vocab_text_cap:])
                    log_p_null = F.log_softmax(null_blk, dim=-1)
                    delta = log_p - log_p_null
                else:
                    log_p_null, delta = None, None

                x0_orig = torch.argmax(log_p, dim=-1)
                if use_what and gamma_what != 0.0:
                    max_lp = log_p.max(dim=-1, keepdim=True).values
                    plausible = log_p >= (max_lp + log_beta)
                    x0 = torch.argmax(torch.where(plausible, log_p + gamma_what * delta, -float("inf")), dim=-1)
                else:
                    x0 = x0_orig

                lp_x0 = log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                lpn_x0 = log_p_null.gather(-1, x0.unsqueeze(-1)).squeeze(-1) if need_null else torch.zeros_like(lp_x0)
                d_x0 = delta.gather(-1, x0.unsqueeze(-1)).squeeze(-1) if need_null else torch.zeros_like(lp_x0)
                score = (lp_x0 + gamma_when * d_x0) if (use_when and gamma_when != 0.0) else lp_x0

                score_m = torch.where(cur_mask, score, -float("inf"))
                k = int(min(nt[0, s].item(), cur_mask.sum().item()))
                if k > 0:
                    _, top_idx = torch.topk(score_m, k=k)
                    sel = x0[top_idx]
                    x_full[0, p_len + bs + top_idx] = sel
                    if need_null:
                        x_null[0, n_len + bs + top_idx] = sel
                    if record_trace:
                        p_sel = log_p[top_idx].exp()
                        ep = -(p_sel * log_p[top_idx].clamp(min=-100.0)).sum(-1)
                        if need_null:
                            pn_sel = log_p_null[top_idx].exp()
                            en = -(pn_sel * log_p_null[top_idx].clamp(min=-100.0)).sum(-1)
                        else:
                            en = torch.zeros_like(ep)
                        rv = gstep / max(1, steps - 1)
                        for mi in range(k):
                            li = int(top_idx[mi].item())
                            gi = bs + li
                            trace_step[gi] = gstep
                            trace_rho[gi] = round(rv, 4)
                            trace_log_p[gi] = round(float(lp_x0[li].item()), 4)
                            trace_log_p_null[gi] = round(float(lpn_x0[li].item()), 4)
                            trace_delta[gi] = round(float(d_x0[li].item()), 4)
                            trace_ent_p[gi] = round(float(ep[mi].item()), 4)
                            trace_ent_null[gi] = round(float(en[mi].item()), 4)
                            trace_score[gi] = round(float(score[li].item()), 4)
                            trace_x0_orig[gi] = int(x0_orig[li].item())
                gstep += 1
            if allow_eos:
                blk_done = x_full[0, p_len + bs : p_len + be]
                if ((blk_done == eot_id) | (blk_done == 126081)).any():
                    break

    raw = x_full[0, p_len:].tolist()
    stop_pos = len(raw)
    for j, tid in enumerate(raw):
        if tid in (eot_id, 126081):
            stop_pos = j
            break
    out_ids = raw[:stop_pos]
    clean_ids = [t for t in out_ids if t != MASK_ID]
    text = tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
    res = {
        "text": text,
        "token_ids": out_ids,
        "token_strs": [tokenizer.decode([t], skip_special_tokens=False) for t in out_ids],
        "stop_pos": stop_pos,
        "num_tokens": len(clean_ids),
        "elapsed_s": round(time.time() - t0, 3),
    }
    if record_trace:
        res["trace"] = {
            "step": trace_step[:stop_pos],
            "rho": trace_rho[:stop_pos],
            "log_p": trace_log_p[:stop_pos],
            "log_p_null": trace_log_p_null[:stop_pos],
            "delta": trace_delta[:stop_pos],
            "ent_p": trace_ent_p[:stop_pos],
            "ent_null": trace_ent_null[:stop_pos],
            "score": trace_score[:stop_pos],
            "flipped": [1 if (trace_x0_orig[j] != -1 and trace_x0_orig[j] != out_ids[j]) else 0 for j in range(stop_pos)],
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n_images", type=int, default=200)
    ap.add_argument("--gen_length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--block_length", type=int, default=128)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out_dir", default=RESULTS_DIR)
    ap.add_argument("--no_trace", action="store_true")
    ap.add_argument("--allow_eos", action="store_true")
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.manifest) as f:
        manifest = json.load(f)[: args.n_images]

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, padding_side="left")
    uni_prompting = UniversalPrompting(
        tok, max_text_len=512,
        special_tokens=("<|soi|>", "<|eoi|>", "<|sov|>", "<|eov|>", "<|t2i|>", "<|mmu|>", "<|t2v|>", "<|v2v|>", "<|lvg|>"),
        ignore_id=-100, cond_dropout_prob=0.0, use_reserved_token=True,
    )
    vq = MAGVITv2.from_pretrained(VQ_DIR).to(device).eval()
    vq.requires_grad_(False)
    model = MMadaModelLM.from_pretrained(MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True).eval()
    print(f"Loaded MMaDA + MAGVITv2 | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    tbl = pq.read_table(PARQUET, columns=["image"])
    img_bytes = {it["file_name"]: tbl["image"][it["parquet_row"]].as_py()["bytes"] for it in manifest}
    del tbl

    text_ids = uni_prompting.text_tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(device).long()
    mmu_tok = torch.tensor([[uni_prompting.sptids_dict["<|mmu|>"]]], device=device, dtype=torch.long)
    soi_tok = torch.tensor([[uni_prompting.sptids_dict["<|soi|>"]]], device=device, dtype=torch.long)
    eoi_tok = torch.tensor([[uni_prompting.sptids_dict["<|eoi|>"]]], device=device, dtype=torch.long)
    null_ids = text_ids

    if args.verify_only:
        it = manifest[0]
        im = image_transform(Image.open(io.BytesIO(img_bytes[it["file_name"]])).convert("RGB"), resolution=args.resolution).unsqueeze(0).to(device)
        img_toks = vq.get_code(im) + len(uni_prompting.text_tokenizer)
        full_ids = torch.cat([mmu_tok, soi_tok, img_toks.long(), eoi_tok, text_ids], dim=1)
        print(f"full_ids={tuple(full_ids.shape)} null_ids={tuple(null_ids.shape)}", flush=True)
        for c in args.configs:
            r = mmada_vpo_generate(model, tok, full_ids, null_ids, args.gen_length, args.steps, args.block_length, beta=args.beta, allow_eos=args.allow_eos, **PRESET_CONFIGS[c])
            print(f"[{c:16s} | {r['elapsed_s']:4.2f}s | tok={r['num_tokens']:3d}] {r['text'][:220]}", flush=True)
        return

    out_paths = {c: os.path.join(args.out_dir, f"{c}.jsonl") for c in args.configs}
    done_sets = {}
    for c in args.configs:
        s = set()
        if os.path.exists(out_paths[c]):
            for l in open(out_paths[c]):
                if l.strip():
                    s.add(json.loads(l)["file_name"])
        done_sets[c] = s
        print(f"{c}: {len(s)}/{len(manifest)} done", flush=True)

    fhs = {c: open(out_paths[c], "a", buffering=1) for c in args.configs}
    tg, done_cnt = time.time(), 0
    total_todo = sum(1 for it in manifest if any(it["file_name"] not in done_sets[c] for c in args.configs))
    try:
        for idx, it in enumerate(manifest):
            fn = it["file_name"]
            pending = [c for c in args.configs if fn not in done_sets[c]]
            if not pending:
                continue
            im = image_transform(Image.open(io.BytesIO(img_bytes[fn])).convert("RGB"), resolution=args.resolution).unsqueeze(0).to(device)
            with torch.no_grad():
                img_toks = vq.get_code(im) + len(uni_prompting.text_tokenizer)
            full_ids = torch.cat([mmu_tok, soi_tok, img_toks.long(), eoi_tok, text_ids], dim=1)
            for c in pending:
                r = mmada_vpo_generate(model, tok, full_ids, null_ids, args.gen_length, args.steps, args.block_length, beta=args.beta, record_trace=(not args.no_trace), allow_eos=args.allow_eos, **PRESET_CONFIGS[c])
                fhs[c].write(json.dumps({"idx": idx, "file_name": fn, "config": c, **r}, ensure_ascii=False) + "\n")
                done_sets[c].add(fn)
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == 1 or done_cnt == total_todo:
                dt = time.time() - tg
                rate = dt / done_cnt
                print(f"[{idx+1:3d}/{len(manifest)} | todo {done_cnt}/{total_todo}] {fn} | {dt/60:.1f}m | {rate:.1f}s/im | ETA={rate*(total_todo-done_cnt)/60:.1f}m", flush=True)
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
