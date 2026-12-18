"""Resumable CHAIR runner for dMLLM decoding baselines (VRCD, AAR) and
orthogonal stacking with Visual-PMI Ordering (When) on LLaDA-V.

Baselines faithfully implemented from source/paper:
1. VRCD (arXiv:2605.25820, infiniteYuanyl/VRCD):
   Last-layer visual attention -> excess over uniform visual support ->
   pairwise Bhattacharyya similarity -> percentile-rank redundancy ->
   confidence-weighted avg redundancy penalty: conf_i * (1 + avg_red_i)^(-alpha)
   over top ceil(lambda * k) candidate window (default alpha=1.5, lambda=2.0).
   Orthogonal stacking (VRCD + When):
   In log-space, log(conf_i * (1 + r_i)^(-alpha)) = score_i - alpha * log(1 + r_i),
   where score_i = log p_i + gamma_when * Delta_i (exact VRCD when gamma_when=0).

2. AAR (Attention-Aware Remasking, Findings of EMNLP 2026, 2026.findings-emnlp.765):
   Last-layer self-attention toward visual tokens A in R^{L x v x h}:
   A'_i = AvgTop_n(A_i across heads, n=16), c_vis_i = AvgTop_m(A'_i across vis tokens, m=4).
   Commit top-k masked positions by c_vis_i (exact Algorithm 1 & Appendix A.1 defaults n=16, m=4).
   Orthogonal stacking (AAR + When):
   score_i = log p_i + log(c_vis_i) + gamma_when * Delta_i (or log(c_vis_i) + gamma_when * Delta_i).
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
import time
from typing import Dict, Optional, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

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

PRESET_CONFIGS = {
    "b128_vrcd":           dict(method="vrcd",     block_length=128, gamma_when=0.0,  vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4),
    "b128_vrcd_when_0.25": dict(method="vrcd",     block_length=128, gamma_when=0.25, vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4),
    "b128_vrcd_when_0.35": dict(method="vrcd",     block_length=128, gamma_when=0.35, vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4),
    "b128_aar":            dict(method="aar",      block_length=128, gamma_when=0.0,  vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4),
    "b128_aar_conf":       dict(method="aar_conf", block_length=128, gamma_when=0.0,  vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4),
    "b128_aar_when_0.25":  dict(method="aar_conf", block_length=128, gamma_when=0.25, vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4),
    "b128_aar_when_0.35":  dict(method="aar_conf", block_length=128, gamma_when=0.35, vrcd_alpha=1.5, vrcd_lam=2.0, aar_n=16, aar_m=4),
}


# ---------------------------------------------------------------------------
# Official VRCD math (from infiniteYuanyl/VRCD llada/vrcd.py)
# ---------------------------------------------------------------------------
def percentile_rank(values: torch.Tensor) -> torch.Tensor:
    values = values.float()
    if int(values.numel()) <= 1:
        return torch.zeros_like(values, dtype=torch.float32)
    if float((values.max() - values.min()).abs().item()) <= 1e-8:
        return torch.zeros_like(values, dtype=torch.float32)
    sorted_values, order = torch.sort(values)
    sorted_ranks = torch.empty_like(sorted_values, dtype=torch.float32)
    length = int(sorted_values.numel())
    i = 0
    while i < length:
        j = i + 1
        cur = float(sorted_values[i].item())
        while j < length and float(sorted_values[j].item()) == cur:
            j += 1
        sorted_ranks[i:j] = (0.5 * float(i + j - 1)) / float(max(length - 1, 1))
        i = j
    ranks = torch.empty_like(sorted_ranks, dtype=torch.float32)
    ranks[order] = sorted_ranks
    return ranks


def build_visual_support_distribution(attn_ci: torch.Tensor) -> torch.Tensor:
    size = int(attn_ci.shape[0])
    if size <= 0 or int(attn_ci.shape[-1]) <= 0:
        return torch.zeros((size, 0), dtype=torch.float32, device=attn_ci.device)
    probs = attn_ci.float().clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    uniform = 1.0 / float(max(int(probs.shape[-1]), 1))
    support = torch.relu(probs - uniform)
    mass = support.sum(dim=-1, keepdim=True)
    return torch.where(mass > 1e-8, support / mass.clamp_min(1e-8), torch.zeros_like(support)).float()


def build_visual_redundancy_matrix(attn_ci: torch.Tensor):
    support = build_visual_support_distribution(attn_ci)
    size = int(support.shape[0])
    redundancy = torch.zeros((size, size), dtype=torch.float32, device=support.device)
    visual_mask = support.sum(dim=-1) > 1e-8
    if size <= 1 or int(support.shape[-1]) <= 0:
        return redundancy, visual_mask

    sqrt_sup = torch.sqrt(support.clamp_min(0.0))
    overlap = torch.matmul(sqrt_sup, sqrt_sup.transpose(0, 1))
    overlap = torch.clamp(overlap, min=0.0, max=1.0)
    overlap.fill_diagonal_(0.0)

    tri = torch.triu_indices(size, size, offset=1, device=support.device)
    valid_pair = visual_mask.index_select(0, tri[0]) & visual_mask.index_select(0, tri[1])
    valid_pair_ids = torch.nonzero(valid_pair, as_tuple=False).squeeze(-1)
    valid_i = tri[0].index_select(0, valid_pair_ids)
    valid_j = tri[1].index_select(0, valid_pair_ids)
    values = overlap[valid_i, valid_j]
    if int(values.numel()) == 0:
        return redundancy, visual_mask
    ranked = percentile_rank(values)
    redundancy[valid_i, valid_j] = ranked
    redundancy[valid_j, valid_i] = ranked
    return redundancy, visual_mask


def vrcd_confweighted_avg_redundancy(
    confidence: torch.Tensor,
    visual_redundancy: torch.Tensor,
    visual_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    size = int(confidence.numel())
    if size <= 1:
        return confidence.new_zeros((size,), dtype=torch.float32)
    conf = confidence.float()
    rel = visual_redundancy.float()
    diag_mask = torch.eye(size, device=rel.device, dtype=torch.bool)
    if visual_mask is None:
        pair_mask = ~diag_mask
    else:
        valid = visual_mask.to(device=rel.device, dtype=torch.bool)
        pair_mask = valid.unsqueeze(0) & valid.unsqueeze(1) & ~diag_mask
    peer_conf = conf.unsqueeze(0).expand(size, -1).clone()
    peer_conf.masked_fill_(~pair_mask, 0.0)
    peer_conf_sum = peer_conf.sum(dim=1, keepdim=True)
    weights = torch.where(
        peer_conf_sum > 1e-8,
        peer_conf / peer_conf_sum.clamp_min(1e-8),
        torch.zeros_like(peer_conf),
    )
    return (weights * rel.masked_fill(~pair_mask, 0.0)).sum(dim=1).float()


# ---------------------------------------------------------------------------
# Last-layer visual attention capture compatible with Fast-dLLM KV cache
# ---------------------------------------------------------------------------
def install_last_layer_attn_capture(model, fast_hook):
    """Wraps ONLY model.model.layers[-1].self_attn.forward to capture post-softmax
    attention from the current generation block queries to visual token keys.
    Returns mutable state dict `attn_state`.
    """
    layer_idx = len(model.model.layers) - 1
    attention_layer = model.model.layers[layer_idx].self_attn
    attn_state = {
        "enabled": False,
        "vis_span": (0, 0),
        "block_start": 0,
        "block_len": 128,
        "vis_attn": None,  # [num_heads, block_len, num_vis] float32
    }

    def wrapped_fast_attention_forward(
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        fast_dllm_cache=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()

        query_states = attention_layer.q_proj(hidden_states)
        key_states = attention_layer.k_proj(hidden_states)
        value_states = attention_layer.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, attention_layer.num_heads, attention_layer.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, attention_layer.num_key_value_heads, attention_layer.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, attention_layer.num_key_value_heads, attention_layer.head_dim
        ).transpose(1, 2)

        cache_offset = 0
        if fast_dllm_cache and len(fast_dllm_cache) > layer_idx:
            cache_offset = fast_dllm_cache[layer_idx][0].shape[-2]

        pos = position_ids + cache_offset if cache_offset > 0 else position_ids
        cos, sin = attention_layer.rotary_emb(value_states, pos)
        query_states, key_states = fast_hook._apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        past_key_value = getattr(attention_layer, "past_key_value", past_key_value)
        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states, value_states, layer_idx, cache_kwargs
            )

        if fast_dllm_cache is not None:
            if len(fast_dllm_cache) <= layer_idx:
                fast_dllm_cache.append((key_states, value_states))
            else:
                past_key, past_value = fast_dllm_cache[layer_idx]
                key_states = torch.cat([past_key, key_states], dim=-2)
                value_states = torch.cat([past_value, value_states], dim=-2)

        key_states = fast_hook._repeat_kv(key_states, attention_layer.num_key_value_groups)
        value_states = fast_hook._repeat_kv(value_states, attention_layer.num_key_value_groups)

        # Capture last-layer attention from generation block -> visual tokens
        if attn_state["enabled"]:
            local_start = 0 if cache_offset > 0 else attn_state["block_start"]
            local_end = local_start + attn_state["block_len"]
            q_blk = query_states[:, :, local_start:local_end, :]
            v0, v1 = attn_state["vis_span"]
            scores = torch.matmul(
                q_blk.float(), key_states.float().transpose(-2, -1)
            ) / math.sqrt(attention_layer.head_dim)
            probs = F.softmax(scores, dim=-1)
            attn_state["vis_attn"] = probs[0, :, :, v0:v1].detach()
            del scores, probs, q_blk

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=None,
            is_causal=False,
            dropout_p=0.0,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, attention_layer.hidden_size)
        attn_output = attention_layer.o_proj(attn_output)
        return attn_output, None, past_key_value

    attention_layer.forward = wrapped_fast_attention_forward
    return attn_state


@torch.no_grad()
def baseline_generate(
    model,
    tokenizer,
    attn_state: Dict,
    full_embeds: torch.Tensor,
    null_embeds: torch.Tensor,
    vis_span: Tuple[int, int],
    method: str = "vrcd",  # "vrcd" | "aar"
    gamma_when: float = 0.0,
    vrcd_alpha: float = 1.5,
    vrcd_lam: float = 2.0,
    aar_n: int = 4,
    aar_m: int = 2,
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
    device = full_embeds.device
    p_len = full_embeds.shape[1]
    n_len = null_embeds.shape[1]
    embed_fn = model.get_model().embed_tokens
    mask_embed = embed_fn(torch.tensor([[MASK_ID]], device=device)).to(full_embeds.dtype)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    resp_ids = torch.full((1, gen_length), MASK_ID, dtype=torch.long, device=device)
    resp_embeds = mask_embed.repeat(1, gen_length, 1).clone()
    x_full = torch.cat([full_embeds, resp_embeds], dim=1)

    need_null = gamma_when != 0.0
    if need_null:
        x_null = torch.cat([null_embeds, resp_embeds.clone()], dim=1)

    found_stop = False
    stop_pos = gen_length
    nfe_full = 0
    nfe_null = 0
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

                # Enable last-layer visual attention capture ONLY on full-image pass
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
                attn_state["enabled"] = False
                vis_attn = attn_state["vis_attn"]  # [H, block_len, num_vis]
                attn_state["vis_attn"] = None
                assert vis_attn is not None, "Failed to capture last-layer visual attention!"

                nfe_full += 1
                logits_blk = logits_tail[0, :block_length, :]
                for tid in FORBIDDEN_TOKENS:
                    logits_blk[:, tid] = torch.where(cur_blk_mask, -float("inf"), logits_blk[:, tid])
                log_p = F.log_softmax(logits_blk, dim=-1)

                x0 = torch.argmax(log_p, dim=-1)
                lp_x0 = log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)

                if need_null:
                    null_b_start = n_len + b_start_rel
                    null_tail, _ = _forward_logits(
                        model,
                        x_null,
                        block_start=null_b_start,
                        step_in_block=s,
                        use_fast_dllm=False,
                        prefix_refresh_interval=prefix_refresh_interval,
                        cache_state=None,
                    )
                    nfe_null += 1
                    null_blk = null_tail[0, :block_length, :]
                    for tid in FORBIDDEN_TOKENS:
                        null_blk[:, tid] = torch.where(
                            cur_blk_mask, -float("inf"), null_blk[:, tid]
                        )
                    log_p_null = F.log_softmax(null_blk, dim=-1)
                    lpn_x0 = log_p_null.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                    d_x0 = lp_x0 - lpn_x0
                else:
                    d_x0 = torch.zeros_like(lp_x0)

                valid_mask = cur_blk_mask.clone()
                if found_stop:
                    rel_stop = max(0, min(block_length, stop_pos - b_start_rel))
                    valid_mask[rel_stop:] = False
                if not valid_mask.any():
                    del vis_attn
                    break

                valid_cnt = int(valid_mask.sum().item())
                k = int(min(num_transfer[0, s].item(), valid_cnt))
                if k <= 0:
                    del vis_attn
                    continue

                if method == "vrcd":
                    base_score = lp_x0 + gamma_when * d_x0
                    base_masked = torch.where(valid_mask, base_score, -float("inf"))
                    window_k = min(valid_cnt, max(k, int(math.ceil(vrcd_lam * k))))
                    if window_k <= 1 or k >= valid_cnt:
                        _, top_idx = torch.topk(base_masked, k=k)
                    else:
                        _, win_idx = torch.topk(base_masked, k=window_k)
                        # Average over heads -> [window_k, num_vis] (official VRCD)
                        attn_ci = vis_attn.mean(dim=0).index_select(0, win_idx)
                        red_mat, vis_mask = build_visual_redundancy_matrix(attn_ci)
                        win_scores = base_score.index_select(0, win_idx)
                        # Scale-invariant positive confidences (exact p(x0) when gamma_when=0)
                        win_conf = torch.exp((win_scores - win_scores.max()).clamp(min=-40.0, max=0.0))
                        avg_red = vrcd_confweighted_avg_redundancy(
                            win_conf, red_mat, visual_mask=vis_mask
                        )
                        # Log-space VRCD score: exact monotone match to conf * (1 + r)^(-alpha)
                        final_win_score = win_scores - vrcd_alpha * torch.log1p(avg_red)
                        _, sub_top = torch.topk(final_win_score, k=k)
                        top_idx = win_idx.index_select(0, sub_top)
                        if debug_stats and s in (0, 15, 31, 47):
                            diag_samples.append(
                                f"s={s} win_k={window_k} avg_red={avg_red.mean().item():.3f} "
                                f"std_base={win_scores.std().item():.3f} pen={(vrcd_alpha*torch.log1p(avg_red)).mean().item():.3f}"
                            )
                elif method in ("aar", "aar_conf"):
                    # vis_attn: [H, block_len, num_vis] -> [block_len, num_vis, H]
                    va = vis_attn.permute(1, 2, 0)
                    n_eff = min(aar_n, va.shape[-1])
                    m_eff = min(aar_m, va.shape[-2])
                    a_prime = va.topk(k=n_eff, dim=-1).values.mean(dim=-1)  # [block_len, num_vis]
                    c_vis = a_prime.topk(k=m_eff, dim=-1).values.mean(dim=-1)  # [block_len]
                    log_cvis = torch.log(c_vis.clamp_min(1e-12))
                    if method == "aar":
                        # Exact EMNLP 2026 Findings Algorithm 1 (monotone in c_vis)
                        score = log_cvis + (gamma_when * d_x0 if gamma_when != 0.0 else 0.0)
                    else:
                        # Joint p(x0) * c_vis (+ Visual-PMI When)
                        score = lp_x0 + log_cvis + (gamma_when * d_x0 if gamma_when != 0.0 else 0.0)
                    score_masked = torch.where(valid_mask, score, -float("inf"))
                    _, top_idx = torch.topk(score_masked, k=k)
                    if debug_stats and s in (0, 15, 31, 47):
                        lc_v = log_cvis[valid_mask]
                        dx_v = d_x0[valid_mask]
                        diag_samples.append(
                            f"s={s} c_vis_mean={c_vis[valid_mask].mean().item():.4f} "
                            f"std_log_cvis={lc_v.std().item():.3f} std_delta={dx_v.std().item():.3f}"
                        )
                else:
                    raise ValueError(f"Unknown method: {method}")

                del vis_attn
                sel_tokens = x0[top_idx]
                sel_embeds = embed_fn(sel_tokens.unsqueeze(0)).to(full_embeds.dtype)[0]
                rel_positions = b_start_rel + top_idx
                resp_ids[0, rel_positions] = sel_tokens
                x_full[0, p_len + rel_positions, :] = sel_embeds
                if need_null:
                    x_null[0, n_len + rel_positions, :] = sel_embeds

                if stop_at_eot:
                    eot_hits = (resp_ids[0] == eot_id).nonzero(as_tuple=False)
                    if eot_hits.numel() > 0:
                        first_eot = int(eot_hits[0, 0].item())
                        if (not found_stop) or (first_eot < stop_pos):
                            stop_pos = first_eot
                            found_stop = True

    out_ids = resp_ids[0, :stop_pos].tolist()
    clean_ids = [tid for tid in out_ids if tid != MASK_ID and tid != eot_id]
    text = tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
    elapsed = time.time() - t_start

    res = {
        "text": text,
        "token_ids": out_ids,
        "stop_pos": stop_pos,
        "num_tokens": len(clean_ids),
        "elapsed_s": round(elapsed, 3),
        "nfe_full": nfe_full,
        "nfe_null": nfe_null,
        "num_vis_tokens": vis_span[1] - vis_span[0],
    }
    if debug_stats:
        res["diag"] = diag_samples
    return res


def load_done(path: str):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(json.loads(line)["file_name"])
                    except Exception:
                        pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--configs",
        nargs="+",
        default=[
            "b128_vrcd",
            "b128_vrcd_when_0.25",
            "b128_vrcd_when_0.35",
            "b128_aar",
            "b128_aar_conf",
            "b128_aar_when_0.25",
            "b128_aar_when_0.35",
        ],
    )
    ap.add_argument("--manifest", default=MANIFEST_200)
    ap.add_argument("--n_images", type=int, default=200)
    ap.add_argument("--gen_length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--prefix_refresh", type=int, default=32)
    ap.add_argument("--verify_only", action="store_true")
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
        item = manifest[0]
        img = Image.open(io.BytesIO(img_bytes_map[item["file_name"]])).convert("RGB")
        full_e, null_e, vspan = build_prompt_embeds(model, tokenizer, img_proc, img, PROMPT)
        print(f"Verify image: {item['file_name']} vis_span={vspan}", flush=True)
        for cfg in args.configs:
            cd = PRESET_CONFIGS[cfg]
            res = baseline_generate(
                model,
                tokenizer,
                attn_state,
                full_e,
                null_e,
                vspan,
                method=cd["method"],
                gamma_when=cd["gamma_when"],
                vrcd_alpha=cd["vrcd_alpha"],
                vrcd_lam=cd["vrcd_lam"],
                aar_n=cd["aar_n"],
                aar_m=cd["aar_m"],
                gen_length=args.gen_length,
                steps=args.steps,
                block_length=cd["block_length"],
                prefix_refresh_interval=args.prefix_refresh,
                debug_stats=True,
            )
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"  [{cfg:20s}] {res['elapsed_s']:5.2f}s | tok={res['num_tokens']:3d} | VRAM={vram:.2f}GB",
                flush=True,
            )
            for d in res.get("diag", []):
                print(f"      diag: {d}", flush=True)
            print(f"      text: {res['text'][:180]}", flush=True)
        return

    out_paths = {}
    done_sets = {}
    for cfg in args.configs:
        assert cfg in PRESET_CONFIGS, f"Unknown config: {cfg}"
        p = os.path.join(RESULTS_DIR, f"{cfg}.jsonl")
        out_paths[cfg] = p
        done_sets[cfg] = load_done(p)
        print(f"Baseline {cfg}: {len(done_sets[cfg])}/{len(manifest)} done -> {p}", flush=True)

    fhs = {cfg: open(out_paths[cfg], "a", buffering=1) for cfg in args.configs}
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
            full_e, null_e, vspan = build_prompt_embeds(model, tokenizer, img_proc, img, PROMPT)
            for cfg in pending:
                cd = PRESET_CONFIGS[cfg]
                res = baseline_generate(
                    model,
                    tokenizer,
                    attn_state,
                    full_e,
                    null_e,
                    vspan,
                    method=cd["method"],
                    gamma_when=cd["gamma_when"],
                    vrcd_alpha=cd["vrcd_alpha"],
                    vrcd_lam=cd["vrcd_lam"],
                    aar_n=cd["aar_n"],
                    aar_m=cd["aar_m"],
                    gen_length=args.gen_length,
                    steps=args.steps,
                    block_length=cd["block_length"],
                    prefix_refresh_interval=args.prefix_refresh,
                )
                rec = {"idx": idx, "file_name": fn, "config": cfg, **res}
                fhs[cfg].write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_sets[cfg].add(fn)
            del full_e, null_e
            processed += 1
            if processed % 10 == 0 or processed == 1 or processed == total_todo:
                dt = time.time() - t0
                rate = dt / max(1, processed)
                eta = rate * (total_todo - processed)
                print(
                    f"[Baselines {idx+1:3d}/{len(manifest)} | todo {processed}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()
    print("ALL BASELINES DONE!", flush=True)


if __name__ == "__main__":
    main()
