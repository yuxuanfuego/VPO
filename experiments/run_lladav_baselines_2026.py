"""Resumable CHAIR-500 runner for 4 additional 2026 dMLLM hallucination baselines on LLaDA-V:
1. VISAGE (Narnaware et al., ECCV 2026, arXiv:2603.25711, Algorithm 1):
   Last-layer visual attention -> per-head smoothing (delta=1e-6) & Shannon spatial entropy ->
   beta-quantile consensus across heads (beta=0.25) -> u_i = c_i * (1 + H_i)^(-alpha) (alpha=0.5).
2. VIG-Sampler (Lee et al., arXiv:2608.26580, Algorithm 1):
   Last-layer visual attention averaged across heads -> median-normalized image-attention mass ->
   r_i = c_i * (m_i / m_med)^gamma (gamma=1.0) -> centered visual attention clipped cosine similarity G ->
   greedy sequential selection maximizing r_i - (lambda / |S|) * sum_{j in S} G_{i,j} (lambda=3.0).
3. StepRefine (Xu et al., NeurIPS 2026, arXiv:2611.12901, official mdlm-steprefine/steprefine/core.py):
   Exact official SpikeDetector + refine_logits (StepRefineConfig defaults: window=16, k=1.5,
   max_refines=8, max_rounds=8, top_p=0.3, entropy_ratio=0.3, kl_epsilon=0.01, degrade_threshold=0.5).
4. VIGOR (Chen et al., NeurIPS 2026, arXiv:2611.05066, official THU-BPM/Vigor/scripts/run_amber_lladav.py):
   Exact masked-visual-token ablation pass (visual tokens replaced by mask_embed, matched Fast-dLLM
   prefix KV cache refreshed every R=32 steps) -> parameter-free visual gain score
   s_i = (c_img - c_noimg) + log((c_img + 1e-8) / (c_noimg + 1e-8)).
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
from typing import Dict, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, _vpo_cfg.STEPREFINE_REPO)
from steprefine.core import SpikeDetector, StepRefineConfig, masked_entropy, refine_logits

from experiments.run_lladav_baselines import install_last_layer_attn_capture, load_done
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
MANIFEST_500 = _vpo_cfg.MANIFEST_500
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_baselines")
PROMPT = "Describe this image in detail."

PRESET_CONFIGS = {
    "b128_visage":      dict(method="visage",      visage_alpha=0.5, visage_beta=0.25, visage_delta=1e-6),
    "b128_vig_sampler": dict(method="vig_sampler", vig_gamma=1.0, vig_lam=3.0),
    "b128_steprefine":  dict(method="steprefine",  sr_window=16, sr_k=1.5),
    "b128_vigor":       dict(method="vigor"),
}


@torch.no_grad()
def new_baseline_generate(
    model,
    tokenizer,
    attn_state: Dict,
    full_embeds: torch.Tensor,
    vis_span: Tuple[int, int],
    cfg: Dict,
    gen_length: int = 128,
    steps: int = 64,
    block_length: int = 128,
    use_fast_dllm: bool = True,
    prefix_refresh_interval: int = 32,
    stop_at_eot: bool = True,
    eot_id: int = EOT_ID,
    debug_stats: bool = False,
) -> Dict:
    t_start = time.time()
    method = cfg["method"]
    device = full_embeds.device
    p_len = full_embeds.shape[1]
    embed_fn = model.get_model().embed_tokens
    embed_weight = embed_fn.weight
    mask_embed = embed_fn(torch.tensor([[MASK_ID]], device=device)).to(full_embeds.dtype)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    resp_ids = torch.full((1, gen_length), MASK_ID, dtype=torch.long, device=device)
    resp_embeds = mask_embed.repeat(1, gen_length, 1).clone()
    x_full = torch.cat([full_embeds, resp_embeds], dim=1)

    need_attn = method in ("visage", "vig_sampler")
    need_ablat = method == "vigor"
    if need_ablat:
        v0, v1 = vis_span
        ablat_prompt = full_embeds.clone()
        ablat_prompt[:, v0:v1, :] = mask_embed
        x_ablat = torch.cat([ablat_prompt, resp_embeds.clone()], dim=1)
        del ablat_prompt

    if method == "steprefine":
        sr_cfg = StepRefineConfig(window=cfg.get("sr_window", 16), k=cfg.get("sr_k", 1.5))
        detector = SpikeDetector(sr_cfg, steps_per_block)
        sr_events = []
        forbidden_tuple = tuple(sorted(set(FORBIDDEN_TOKENS) | {MASK_ID}))

    found_stop = False
    stop_pos = gen_length
    nfe_full = 0
    nfe_aux = 0
    diag_samples = []

    with torch.amp.autocast("cuda", dtype=torch.float16):
        for b in range(num_blocks):
            b_start_rel = b * block_length
            b_end_rel = (b + 1) * block_length
            if found_stop and stop_pos <= b_start_rel:
                break

            blk_mask_init = resp_ids[:, b_start_rel:b_end_rel] == MASK_ID
            num_transfer = _get_num_transfer_tokens(blk_mask_init, steps_per_block)
            full_cache = None
            ablat_cache = None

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
                if need_ablat and use_fast_dllm and (s % prefix_refresh_interval == 0) and ablat_cache is not None:
                    ablat_cache.clear()
                    ablat_cache = None

                if need_attn:
                    attn_state["enabled"] = True
                    attn_state["vis_span"] = vis_span
                    attn_state["block_start"] = full_b_start
                    attn_state["block_len"] = block_length
                    attn_state["vis_attn"] = None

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

                if need_attn:
                    attn_state["enabled"] = False
                    vis_attn = attn_state["vis_attn"]  # [H, block_len, num_vis]
                    attn_state["vis_attn"] = None
                    assert vis_attn is not None, "Failed to capture last-layer visual attention!"

                # StepRefine: detect entropy spike on masked positions and perform latent soft-embed refinement
                if method == "steprefine":
                    blk_logits_3d = logits_tail[:, :block_length, :].clone()
                    del logits_tail
                    ent_bits = masked_entropy(blk_logits_3d, cur_blk_mask)
                    if detector.observe(s, ent_bits):
                        resp_blk_view = x_full[:, full_b_start : full_b_start + block_length, :].clone()

                        def _sr_forward(mod_resp_embeds: torch.Tensor) -> torch.Tensor:
                            nonlocal nfe_aux
                            nfe_aux += 1
                            if use_fast_dllm and full_cache is not None:
                                out = model.model(inputs_embeds=mod_resp_embeds, fast_dllm_cache=full_cache)
                                return model.lm_head(out[0]).float()
                            tmp_full = x_full.clone()
                            tmp_full[:, full_b_start : full_b_start + block_length, :] = mod_resp_embeds
                            out = model.model(inputs_embeds=tmp_full)
                            return model.lm_head(out[0][:, full_b_start : full_b_start + block_length, :]).float()

                        refined_3d, ev = refine_logits(
                            _sr_forward,
                            resp_blk_view,
                            blk_logits_3d,
                            cur_blk_mask,
                            embed_weight,
                            forbidden_tuple,
                            sr_cfg,
                        )
                        detector.previous_entropy = ev["entropy_after_bits"]
                        sr_events.append({"step": s, **ev})
                        logits_blk = refined_3d[0]
                    else:
                        logits_blk = blk_logits_3d[0]
                else:
                    logits_blk = logits_tail[0, :block_length, :].clone()
                    del logits_tail

                for tid in FORBIDDEN_TOKENS:
                    logits_blk[:, tid] = torch.where(cur_blk_mask, -float("inf"), logits_blk[:, tid])
                log_p = F.log_softmax(logits_blk, dim=-1)
                x0 = torch.argmax(log_p, dim=-1)
                lp_x0 = log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)

                k = int(num_transfer[0, s].item())
                m_idx = torch.nonzero(cur_blk_mask, as_tuple=False).squeeze(-1)
                n_masked = int(m_idx.numel())
                k_eff = min(k, n_masked)
                if k_eff <= 0:
                    continue

                if method == "visage":
                    # Algorithm 1 (Narnaware et al., ECCV 2026, arXiv:2603.25711)
                    alpha = float(cfg["visage_alpha"])
                    beta = float(cfg["visage_beta"])
                    delta = float(cfg["visage_delta"])
                    a_m = vis_attn[:, m_idx, :].float()  # [H, M, N_vis]
                    n_vis = a_m.shape[-1]
                    z = a_m.sum(dim=-1, keepdim=True) + delta
                    a_tilde = (a_m + delta / float(n_vis)) / z
                    h_head = -(a_tilde * torch.log(a_tilde.clamp_min(1e-12))).sum(dim=-1)  # [H, M]
                    h_sorted, _ = torch.sort(h_head, dim=0)
                    q_idx = max(0, min(h_head.shape[0] - 1, math.ceil(beta * h_head.shape[0]) - 1))
                    h_i = h_sorted[q_idx]  # [M]
                    c_i = torch.exp(lp_x0[m_idx].double()).float()
                    scores = c_i * torch.pow(1.0 + h_i, -alpha)
                    _, top_local = torch.topk(scores, k=k_eff)
                    sel_rel = m_idx[top_local]
                    if debug_stats and s in (0, 16, 32):
                        diag_samples.append({
                            "s": s,
                            "H_mean": round(float(h_i.mean()), 3),
                            "H_min": round(float(h_i.min()), 3),
                            "H_max": round(float(h_i.max()), 3),
                        })

                elif method == "vig_sampler":
                    # Algorithm 1 (Lee et al., arXiv:2608.26580)
                    vig_gamma = float(cfg["vig_gamma"])
                    vig_lam = float(cfg["vig_lam"])
                    a_avg = vis_attn.mean(dim=0)[m_idx].float()  # [M, N_vis]
                    m_mass = a_avg.sum(dim=-1)  # [M]
                    m_med = m_mass.median().clamp_min(1e-12)
                    c_i = torch.exp(lp_x0[m_idx].double()).float()
                    r_score = c_i * torch.pow((m_mass / m_med).clamp_min(0.0), vig_gamma)
                    a_centered = a_avg - a_avg.mean(dim=0, keepdim=True)
                    a_norm = F.normalize(a_centered, p=2, dim=-1, eps=1e-12)
                    g_mat = (a_norm @ a_norm.T).clamp_min(0.0)
                    g_mat.fill_diagonal_(0.0)

                    chosen = []
                    avail = torch.ones(n_masked, dtype=torch.bool, device=device)
                    sim_sum = torch.zeros(n_masked, dtype=torch.float32, device=device)
                    for step_sel in range(k_eff):
                        if step_sel == 0:
                            q_sc = r_score.clone()
                        else:
                            q_sc = r_score - (vig_lam / float(step_sel)) * sim_sum
                        q_sc = q_sc.masked_fill(~avail, -float("inf"))
                        best_local = int(torch.argmax(q_sc).item())
                        chosen.append(best_local)
                        avail[best_local] = False
                        sim_sum = sim_sum + g_mat[:, best_local]
                    sel_rel = m_idx[torch.tensor(chosen, dtype=torch.long, device=device)]
                    if debug_stats and s in (0, 16, 32):
                        diag_samples.append({
                            "s": s,
                            "m_med": round(float(m_med), 4),
                            "r_max": round(float(r_score.max()), 4),
                            "G_mean": round(float(g_mat.mean()), 4),
                        })

                elif method == "steprefine":
                    # Confidence ranking on refined logits (exact core.py step 3)
                    c_i = torch.exp(lp_x0[m_idx].double())
                    _, top_local = torch.topk(c_i, k=k_eff)
                    sel_rel = m_idx[top_local]

                elif method == "vigor":
                    # Official THU-BPM/Vigor Eq. 7 + masked visual token ablation
                    ablat_tail, ablat_cache = _forward_logits(
                        model,
                        x_ablat,
                        block_start=full_b_start,
                        step_in_block=s,
                        use_fast_dllm=use_fast_dllm,
                        prefix_refresh_interval=prefix_refresh_interval,
                        cache_state=ablat_cache,
                    )
                    nfe_aux += 1
                    ablat_blk = ablat_tail[0, :block_length, :].clone()
                    del ablat_tail
                    for tid in FORBIDDEN_TOKENS:
                        ablat_blk[:, tid] = torch.where(cur_blk_mask, -float("inf"), ablat_blk[:, tid])
                    p_img = F.softmax(logits_blk.double(), dim=-1)
                    p_noimg = F.softmax(ablat_blk.double(), dim=-1)
                    c_img = p_img.gather(-1, x0.unsqueeze(-1)).squeeze(-1)[m_idx]
                    c_noimg = p_noimg.gather(-1, x0.unsqueeze(-1)).squeeze(-1)[m_idx]
                    eps = 1e-8
                    vigor_s = (c_img - c_noimg) + (
                        torch.log(c_img.clamp_min(eps)) - torch.log(c_noimg.clamp_min(eps))
                    )
                    _, top_local = torch.topk(vigor_s, k=k_eff)
                    sel_rel = m_idx[top_local]
                    if debug_stats and s in (0, 16, 32):
                        diag_samples.append({
                            "s": s,
                            "s_max": round(float(vigor_s.max()), 3),
                            "s_med": round(float(vigor_s.median()), 3),
                        })
                else:
                    raise ValueError(f"Unknown method: {method}")

                sel_global_resp = b_start_rel + sel_rel
                sel_tokens = x0[sel_rel]
                resp_ids[0, sel_global_resp] = sel_tokens
                sel_embeds = embed_fn(sel_tokens).to(full_embeds.dtype)
                x_full[0, p_len + sel_global_resp] = sel_embeds
                if need_ablat:
                    x_ablat[0, p_len + sel_global_resp] = sel_embeds

                if stop_at_eot:
                    eot_hits = (sel_tokens == eot_id).nonzero(as_tuple=False).flatten()
                    if eot_hits.numel() > 0:
                        earliest = int(sel_global_resp[eot_hits].min().item())
                        if earliest < stop_pos:
                            stop_pos = earliest
                            found_stop = True

            if full_cache is not None:
                full_cache.clear()
                full_cache = None
            if ablat_cache is not None:
                ablat_cache.clear()
                ablat_cache = None

    final_ids = resp_ids[0, :stop_pos].tolist()
    final_ids = [tid for tid in final_ids if tid != MASK_ID]
    text = tokenizer.decode(final_ids, skip_special_tokens=True).strip()
    out = {
        "text": text,
        "num_tokens": len(final_ids),
        "stop_pos": int(stop_pos),
        "elapsed_s": round(time.time() - t_start, 3),
        "nfe_full": nfe_full,
        "nfe_aux": nfe_aux,
        "flip_count": 0,
        "total_committed": len(final_ids),
    }
    if method == "steprefine":
        out["sr_n_events"] = len(sr_events)
        out["sr_total_rounds"] = sum(e["rounds_done"] for e in sr_events)
        if debug_stats:
            out["sr_events"] = [
                {
                    "step": e["step"],
                    "rounds": e["rounds_done"],
                    "reason": e["stop_reason"],
                    "gain": round(e["snr_gain_bits"], 3),
                }
                for e in sr_events
            ]
    if debug_stats:
        out["diag"] = diag_samples
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--manifest", default=MANIFEST_500)
    ap.add_argument("--n_images", type=int, default=500)
    ap.add_argument("--gen_length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--prefix_refresh", type=int, default=32)
    ap.add_argument("--verify_only", action="store_true")
    ap.add_argument("--verify_n", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.manifest) as f:
        manifest = json.load(f)[: args.n_images]

    tbl = pq.read_table(PARQUET, columns=["image"])
    img_bytes_map = {
        item["file_name"]: tbl["image"][item["parquet_row"]].as_py()["bytes"] for item in manifest
    }
    del tbl

    tokenizer, model, img_proc, fast_hook = load_llada_v(MODEL_DIR, use_fast_dllm=True)
    attn_state = install_last_layer_attn_capture(model, fast_hook)

    if args.verify_only:
        for vi in range(min(args.verify_n, len(manifest))):
            item = manifest[vi]
            img = Image.open(io.BytesIO(img_bytes_map[item["file_name"]])).convert("RGB")
            full_e, _, vspan = build_prompt_embeds(model, tokenizer, img_proc, img, PROMPT)
            print(f"=== Verify [{vi}] {item['file_name']} vis_span={vspan} ===", flush=True)
            for cfg_name in args.configs:
                cd = PRESET_CONFIGS[cfg_name]
                torch.cuda.reset_peak_memory_stats()
                res = new_baseline_generate(
                    model, tokenizer, attn_state, full_e, vspan, cd,
                    gen_length=args.gen_length, steps=args.steps, block_length=128,
                    prefix_refresh_interval=args.prefix_refresh, debug_stats=True,
                )
                vram = torch.cuda.max_memory_allocated() / 1e9
                extra = (
                    f" | sr_ev={res.get('sr_n_events', 0)}/{res.get('sr_total_rounds', 0)}"
                    if cd["method"] == "steprefine"
                    else ""
                )
                print(
                    f"  [{cfg_name:18s}] {res['elapsed_s']:5.2f}s | nfe={res['nfe_full']}+{res['nfe_aux']} | "
                    f"tok={res['num_tokens']:3d} | VRAM={vram:.2f}GB{extra}",
                    flush=True,
                )
                if vi == 0:
                    print(f"      text: {res['text'][:190]}", flush=True)
                    if res.get("sr_events"):
                        print(f"      sr_events: {res['sr_events']}", flush=True)
                    if res.get("diag"):
                        print(f"      diag: {res['diag']}", flush=True)
        return

    out_paths = {}
    done_sets = {}
    for cfg_name in args.configs:
        assert cfg_name in PRESET_CONFIGS, f"Unknown config: {cfg_name}"
        p = os.path.join(RESULTS_DIR, f"{cfg_name}.jsonl")
        out_paths[cfg_name] = p
        done_sets[cfg_name] = load_done(p)
        print(f"Baseline {cfg_name}: {len(done_sets[cfg_name])}/{len(manifest)} done -> {p}", flush=True)

    fhs = {c: open(out_paths[c], "a", buffering=1) for c in args.configs}
    t0 = time.time()
    processed = 0
    total_todo = sum(
        1 for it in manifest if any(it["file_name"] not in done_sets[c] for c in args.configs)
    )
    try:
        for idx, item in enumerate(manifest):
            fn = item["file_name"]
            pending = [c for c in args.configs if fn not in done_sets[c]]
            if not pending:
                continue
            img = Image.open(io.BytesIO(img_bytes_map[fn])).convert("RGB")
            full_e, _, vspan = build_prompt_embeds(model, tokenizer, img_proc, img, PROMPT)
            for cfg_name in pending:
                res = new_baseline_generate(
                    model, tokenizer, attn_state, full_e, vspan, PRESET_CONFIGS[cfg_name],
                    gen_length=args.gen_length, steps=args.steps, block_length=128,
                    prefix_refresh_interval=args.prefix_refresh,
                )
                rec = {"idx": idx, "file_name": fn, "config": cfg_name, **res}
                fhs[cfg_name].write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_sets[cfg_name].add(fn)
            del full_e
            torch.cuda.empty_cache()
            processed += 1
            if processed % 10 == 0 or processed == 1 or processed == total_todo:
                dt = time.time() - t0
                rate = dt / max(1, processed)
                eta = rate * (total_todo - processed)
                print(
                    f"[NewBaselines {idx+1:3d}/{len(manifest)} | todo {processed}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()
    print("ALL NEW BASELINES DONE!", flush=True)


if __name__ == "__main__":
    main()
