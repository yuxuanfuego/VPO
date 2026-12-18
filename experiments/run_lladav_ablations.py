"""Reviewer-requested GPU ablations on LLaDA-V-8B CHAIR-200 (N=200, L=128, S=64, Fast-dLLM R=32):
  1. b128_drop_puregain : 2x2 Cell (1,2) -- drop-image null branch + VIGOR Eq.7 pure visual gain (no log p anchor)
  2. b128_mask_vpo_0.35 : 2x2 Cell (2,1) -- mask-image null branch + VPO rule (log p + 0.35 * Delta, clip=10)
  3. b128_random_order  : Causal control -- uniform random unmasking order (0% token flips, seeded per image)

Paired with existing CHAIR-200 runs:
  - b128_when_0.35 (2x2 Cell (1,1): drop-image + VPO log p + 0.35 * Delta)
  - b128_vigor     (2x2 Cell (2,2): mask-image + VIGOR Eq.7 pure visual gain)
  - b128_base      (Confidence order) & b128_anti_0.5 (Reverse Visual-PMI order)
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
import time
from typing import Dict, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

from experiments.run_lladav_baselines import load_done
from vpo.sampler import (
    EOT_ID,
    FORBIDDEN_TOKENS,
    MASK_ID,
    _forward_logits,
    _get_num_transfer_tokens,
    build_prompt_embeds,
    load_llada_v,
)

MODEL_DIR = _vpo_cfg.LLADA_V_MODEL
PARQUET = _vpo_cfg.COCO_PARQUET
MANIFEST_200 = _vpo_cfg.MANIFEST_200
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_baselines")
PROMPT = "Describe this image in detail."


@torch.no_grad()
def ablation_generate(
    model,
    tokenizer,
    full_embeds: torch.Tensor,
    null_embeds: torch.Tensor,
    vis_span: Tuple[int, int],
    mode: str,
    seed: int = 42,
    gamma: float = 0.35,
    delta_clip: float = 10.0,
    gen_length: int = 128,
    steps: int = 64,
    block_length: int = 128,
    use_fast_dllm: bool = True,
    prefix_refresh_interval: int = 32,
    stop_at_eot: bool = True,
    eot_id: int = EOT_ID,
) -> Dict:
    t_start = time.time()
    device = full_embeds.device
    p_len = full_embeds.shape[1]
    n_len = null_embeds.shape[1]
    embed_fn = model.get_model().embed_tokens
    mask_embed = embed_fn(torch.tensor([[MASK_ID]], device=device)).to(full_embeds.dtype)

    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks

    resp_ids = torch.full((1, gen_length), MASK_ID, dtype=torch.long, device=device)
    resp_embeds = mask_embed.repeat(1, gen_length, 1).clone()
    x_full = torch.cat([full_embeds, resp_embeds], dim=1)

    x_aux = None
    aux_is_mask = mode == "mask_vpo"
    aux_is_drop = mode == "drop_puregain"
    if aux_is_mask:
        v0, v1 = vis_span
        ablat_prompt = full_embeds.clone()
        ablat_prompt[:, v0:v1, :] = mask_embed
        x_aux = torch.cat([ablat_prompt, resp_embeds.clone()], dim=1)
        del ablat_prompt
    elif aux_is_drop:
        x_aux = torch.cat([null_embeds, resp_embeds.clone()], dim=1)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    found_stop = False
    stop_pos = gen_length
    nfe_full = 0
    nfe_aux = 0

    with torch.amp.autocast("cuda", dtype=torch.float16):
        for b in range(num_blocks):
            b_start_rel = b * block_length
            b_end_rel = (b + 1) * block_length
            if found_stop and stop_pos <= b_start_rel:
                break

            blk_mask_init = resp_ids[:, b_start_rel:b_end_rel] == MASK_ID
            num_transfer = _get_num_transfer_tokens(blk_mask_init, steps_per_block)
            full_cache = None
            aux_cache = None

            for s in range(steps_per_block):
                resp_mask = resp_ids[0] == MASK_ID
                if found_stop and (not resp_mask[:stop_pos].any()):
                    break
                cur_blk_mask = resp_mask[b_start_rel:b_end_rel]
                if not cur_blk_mask.any():
                    break

                full_b_start = p_len + b_start_rel
                if use_fast_dllm and (s % prefix_refresh_interval == 0) and full_cache is not None:
                    full_cache.clear()
                    full_cache = None
                if aux_is_mask and use_fast_dllm and (s % prefix_refresh_interval == 0) and aux_cache is not None:
                    aux_cache.clear()
                    aux_cache = None

                logits_tail, full_cache = _forward_logits(
                    model,
                    x_full,
                    block_start=full_b_start,
                    step_in_block=s,
                    use_fast_dllm=use_fast_dllm,
                    prefix_refresh_interval=prefix_refresh_interval,
                    cache_state=full_cache,
                )
                nfe_full += 1
                logits_blk = logits_tail[0, :block_length, :].clone()
                del logits_tail

                for tid in FORBIDDEN_TOKENS:
                    logits_blk[:, tid] = torch.where(cur_blk_mask, -float("inf"), logits_blk[:, tid])

                log_p = F.log_softmax(logits_blk, dim=-1)
                x0 = torch.argmax(log_p, dim=-1)
                lp_x0 = log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)

                valid_mask = cur_blk_mask.clone()
                if found_stop:
                    rel_stop = max(0, min(block_length, stop_pos - b_start_rel))
                    valid_mask[rel_stop:] = False
                if not valid_mask.any():
                    break

                k = int(min(num_transfer[0, s].item(), valid_mask.sum().item()))
                if k <= 0:
                    continue

                if mode == "random_order":
                    rand_s = torch.rand(block_length, device=device, generator=gen)
                    score = torch.where(valid_mask, rand_s, -float("inf"))
                elif mode == "drop_puregain":
                    aux_b_start = n_len + b_start_rel
                    aux_tail, _ = _forward_logits(
                        model,
                        x_aux,
                        block_start=aux_b_start,
                        step_in_block=s,
                        use_fast_dllm=False,
                        prefix_refresh_interval=prefix_refresh_interval,
                        cache_state=None,
                    )
                    nfe_aux += 1
                    aux_blk = aux_tail[0, :block_length, :].clone()
                    del aux_tail
                    for tid in FORBIDDEN_TOKENS:
                        aux_blk[:, tid] = torch.where(cur_blk_mask, -float("inf"), aux_blk[:, tid])
                    p_img = F.softmax(logits_blk.double(), dim=-1)
                    p_noimg = F.softmax(aux_blk.double(), dim=-1)
                    c_img = p_img.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                    c_noimg = p_noimg.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                    eps = 1e-8
                    vigor_s = (c_img - c_noimg) + (
                        torch.log(c_img.clamp_min(eps)) - torch.log(c_noimg.clamp_min(eps))
                    )
                    score = torch.where(valid_mask, vigor_s.float(), -float("inf"))
                elif mode == "mask_vpo":
                    aux_tail, aux_cache = _forward_logits(
                        model,
                        x_aux,
                        block_start=full_b_start,
                        step_in_block=s,
                        use_fast_dllm=use_fast_dllm,
                        prefix_refresh_interval=prefix_refresh_interval,
                        cache_state=aux_cache,
                    )
                    nfe_aux += 1
                    aux_blk = aux_tail[0, :block_length, :].clone()
                    del aux_tail
                    for tid in FORBIDDEN_TOKENS:
                        aux_blk[:, tid] = torch.where(cur_blk_mask, -float("inf"), aux_blk[:, tid])
                    log_p_aux = F.log_softmax(aux_blk, dim=-1)
                    delta = (log_p - log_p_aux).clamp(-delta_clip, delta_clip)
                    d_x0 = delta.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                    raw_score = lp_x0 + gamma * d_x0
                    score = torch.where(valid_mask, raw_score, -float("inf"))
                else:
                    raise ValueError(mode)

                _, top_idx = torch.topk(score, k=k)
                sel_tokens = x0[top_idx]
                sel_embeds = embed_fn(sel_tokens.unsqueeze(0)).to(full_embeds.dtype)[0]
                rel_positions = b_start_rel + top_idx
                resp_ids[0, rel_positions] = sel_tokens
                x_full[0, p_len + rel_positions, :] = sel_embeds
                if x_aux is not None:
                    aux_off = n_len if aux_is_drop else p_len
                    x_aux[0, aux_off + rel_positions, :] = sel_embeds

                if stop_at_eot:
                    eot_hits = torch.nonzero(sel_tokens == eot_id, as_tuple=False).squeeze(-1)
                    if eot_hits.numel() > 0:
                        earliest = int(rel_positions[eot_hits].min().item())
                        if earliest < stop_pos:
                            stop_pos = earliest
                            found_stop = True

            if full_cache is not None:
                full_cache.clear()
            if aux_cache is not None:
                aux_cache.clear()

    out_ids = resp_ids[0, :stop_pos].tolist()
    out_ids = [t for t in out_ids if t not in (MASK_ID, eot_id)]
    text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    return {
        "text": text,
        "num_tokens": len(out_ids),
        "stop_pos": int(stop_pos),
        "elapsed_s": round(time.time() - t_start, 3),
        "nfe_full": nfe_full,
        "nfe_aux": nfe_aux,
        "flip_rate": 0.0,
    }


CONFIG_SPECS = {
    "b128_drop_puregain": dict(mode="drop_puregain"),
    "b128_mask_vpo_0.35": dict(mode="mask_vpo", gamma=0.35),
    "b128_random_order":  dict(mode="random_order"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIG_SPECS.keys()))
    ap.add_argument("--n_images", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    manifest = json.load(open(MANIFEST_200))[: args.n_images]
    tbl = pq.read_table(PARQUET, columns=["image"])
    img_bytes_map = {item["file_name"]: tbl["image"][item["parquet_row"]].as_py()["bytes"] for item in manifest}
    del tbl

    tokenizer, model, img_proc, _ = load_llada_v(MODEL_DIR, use_fast_dllm=True)
    out_paths = {c: os.path.join(RESULTS_DIR, f"{c}.jsonl") for c in args.configs}
    done_sets = {c: load_done(out_paths[c]) for c in args.configs}
    for c in args.configs:
        print(f"ABL {c}: {len(done_sets[c])}/{len(manifest)} done -> {out_paths[c]}", flush=True)

    fhs = {c: open(out_paths[c], "a", buffering=1) for c in args.configs}
    t0 = time.time()
    processed = 0
    total_todo = sum(1 for item in manifest if any(item["file_name"] not in done_sets[c] for c in args.configs))
    try:
        for idx, item in enumerate(manifest):
            fn = item["file_name"]
            pending = [c for c in args.configs if fn not in done_sets[c]]
            if not pending:
                continue
            img = Image.open(io.BytesIO(img_bytes_map[fn])).convert("RGB")
            full_e, null_e, vspan = build_prompt_embeds(model, tokenizer, img_proc, img, PROMPT)
            for c in pending:
                res = ablation_generate(
                    model, tokenizer, full_e, null_e, vspan,
                    seed=42 + idx, **CONFIG_SPECS[c]
                )
                rec = {"idx": idx, "file_name": fn, "config": c, **res}
                fhs[c].write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_sets[c].add(fn)
            del full_e, null_e
            torch.cuda.empty_cache()
            processed += 1
            if processed % 10 == 0 or processed == 1 or processed == total_todo:
                dt = time.time() - t0
                rate = dt / max(1, processed)
                eta = rate * (total_todo - processed)
                print(
                    f"[ABL {idx+1:3d}/{len(manifest)} | todo {processed}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()
    print("ALL REVIEWER ABLATIONS DONE!", flush=True)


if __name__ == "__main__":
    main()
