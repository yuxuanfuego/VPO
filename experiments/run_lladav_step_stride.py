"""Stage 2A: Denoising-step sensitivity (S in {32, 64, 128}) & Stride-2 Delta reuse ablation
on LLaDA-V-8B CHAIR-200 (N=200, L=128, B=128, Fast-dLLM R=32):
  1. b128_s32_base            : S=32 (k_t=4/step), Base confidence order
  2. b128_s32_vpo_0.35        : S=32 (k_t=4/step), VPO (gamma=0.35)
  3. b128_s128_base           : S=128 (k_t=1/step), Base confidence order
  4. b128_s128_vpo_0.35       : S=128 (k_t=1/step), VPO (gamma=0.35)
  5. b128_s64_vpo_0.35_stride2: S=64 (k_t=2/step), VPO (gamma=0.35) refreshing drop-image null logits every 2 steps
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
    vpo_generate,
)

MODEL_DIR = _vpo_cfg.LLADA_V_MODEL
PARQUET = _vpo_cfg.COCO_PARQUET
MANIFEST_200 = _vpo_cfg.MANIFEST_200
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_baselines")
PROMPT = "Describe this image in detail."


@torch.no_grad()
def vpo_stride_generate(
    model,
    tokenizer,
    full_embeds: torch.Tensor,
    null_embeds: torch.Tensor,
    gamma: float = 0.35,
    null_stride: int = 2,
    delta_clip: float = 10.0,
    gen_length: int = 128,
    steps: int = 64,
    block_length: int = 128,
    prefix_refresh_interval: int = 32,
    eot_id: int = EOT_ID,
) -> Dict:
    t_start = time.time()
    device = full_embeds.device
    p_len = full_embeds.shape[1]
    n_len = null_embeds.shape[1]
    embed_fn = model.get_model().embed_tokens
    mask_embed = embed_fn(torch.tensor([[MASK_ID]], device=device)).to(full_embeds.dtype)

    resp_ids = torch.full((1, gen_length), MASK_ID, dtype=torch.long, device=device)
    resp_embeds = mask_embed.repeat(1, gen_length, 1).clone()
    x_full = torch.cat([full_embeds, resp_embeds], dim=1)
    x_null = torch.cat([null_embeds, resp_embeds.clone()], dim=1)

    blk_mask_init = resp_ids == MASK_ID
    num_transfer = _get_num_transfer_tokens(blk_mask_init, steps)
    full_cache = None
    cached_log_p_null = None

    found_stop = False
    stop_pos = gen_length
    nfe_full = 0
    nfe_null = 0

    with torch.amp.autocast("cuda", dtype=torch.float16):
        for s in range(steps):
            resp_mask = resp_ids[0] == MASK_ID
            if found_stop and (not resp_mask[:stop_pos].any()):
                break
            if not resp_mask.any():
                break

            if (s % prefix_refresh_interval == 0) and full_cache is not None:
                full_cache.clear()
                full_cache = None

            logits_tail, full_cache = _forward_logits(
                model,
                x_full,
                block_start=p_len,
                step_in_block=s,
                use_fast_dllm=True,
                prefix_refresh_interval=prefix_refresh_interval,
                cache_state=full_cache,
            )
            nfe_full += 1
            logits_blk = logits_tail[0, :gen_length, :].clone()
            del logits_tail
            for tid in FORBIDDEN_TOKENS:
                logits_blk[:, tid] = torch.where(resp_mask, -float("inf"), logits_blk[:, tid])
            log_p = F.log_softmax(logits_blk, dim=-1)

            if (s % null_stride == 0) or (cached_log_p_null is None):
                null_tail, _ = _forward_logits(
                    model,
                    x_null,
                    block_start=n_len,
                    step_in_block=s,
                    use_fast_dllm=False,
                    prefix_refresh_interval=prefix_refresh_interval,
                    cache_state=None,
                )
                nfe_null += 1
                null_blk = null_tail[0, :gen_length, :].clone()
                del null_tail
                for tid in FORBIDDEN_TOKENS:
                    null_blk[:, tid] = torch.where(resp_mask, -float("inf"), null_blk[:, tid])
                cached_log_p_null = F.log_softmax(null_blk, dim=-1)

            x0 = torch.argmax(log_p, dim=-1)
            lp_x0 = log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            lpn_x0 = cached_log_p_null.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            d_x0 = (lp_x0 - lpn_x0).clamp(-delta_clip, delta_clip)
            score = lp_x0 + gamma * d_x0

            valid_mask = resp_mask.clone()
            if found_stop:
                valid_mask[stop_pos:] = False
            if not valid_mask.any():
                break
            k = int(min(num_transfer[0, s].item(), valid_mask.sum().item()))
            if k <= 0:
                continue

            score_masked = torch.where(valid_mask, score, -float("inf"))
            _, top_idx = torch.topk(score_masked, k=k)
            sel_tokens = x0[top_idx]
            sel_embeds = embed_fn(sel_tokens.unsqueeze(0)).to(full_embeds.dtype)[0]
            resp_ids[0, top_idx] = sel_tokens
            x_full[0, p_len + top_idx, :] = sel_embeds
            x_null[0, n_len + top_idx, :] = sel_embeds

            eot_hits = torch.nonzero(sel_tokens == eot_id, as_tuple=False).squeeze(-1)
            if eot_hits.numel() > 0:
                earliest = int(top_idx[eot_hits].min().item())
                if earliest < stop_pos:
                    stop_pos = earliest
                    found_stop = True

        if full_cache is not None:
            full_cache.clear()

    out_ids = [t for t in resp_ids[0, :stop_pos].tolist() if t not in (MASK_ID, eot_id)]
    text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    return {
        "text": text,
        "num_tokens": len(out_ids),
        "stop_pos": int(stop_pos),
        "elapsed_s": round(time.time() - t_start, 3),
        "nfe_full": nfe_full,
        "nfe_null": nfe_null,
        "flip_rate": 0.0,
    }


CONFIGS = {
    "b128_s32_base":             ("vpo", dict(steps=32,  use_when=False, gamma_when=0.0,  null_mode="none")),
    "b128_s32_vpo_0.35":         ("vpo", dict(steps=32,  use_when=True,  gamma_when=0.35, null_mode="drop")),
    "b128_s128_base":            ("vpo", dict(steps=128, use_when=False, gamma_when=0.0,  null_mode="none")),
    "b128_s128_vpo_0.35":        ("vpo", dict(steps=128, use_when=True,  gamma_when=0.35, null_mode="drop")),
    "b128_s64_vpo_0.35_stride2": ("stride", dict(steps=64, gamma=0.35, null_stride=2)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS.keys()))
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
        print(f"2A {c}: {len(done_sets[c])}/{len(manifest)} done -> {out_paths[c]}", flush=True)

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
                kind, kw = CONFIGS[c]
                if kind == "vpo":
                    res = vpo_generate(
                        model, tokenizer, full_e, null_e, vspan,
                        gen_length=128, block_length=128, use_what=False, gamma_what=0.0,
                        use_fast_dllm=True, prefix_refresh_interval=32, record_trace=False, **kw
                    )
                else:
                    res = vpo_stride_generate(
                        model, tokenizer, full_e, null_e,
                        gen_length=128, block_length=128, prefix_refresh_interval=32, **kw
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
                    f"[2A {idx+1:3d}/{len(manifest)} | todo {processed}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()
    print("STAGE 2A DONE!", flush=True)


if __name__ == "__main__":
    main()
