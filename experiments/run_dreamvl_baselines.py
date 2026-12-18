"""Resumable CHAIR-200 runner for all 2026 dMLLM baselines + VRCD+VPO on Dream-VL-7B (exact uncached).

Faithfully reproduces all 6 dMLLM baselines on Dream-VL-7B (Qwen2-ViT + Dream-7B shifted-logit):
1. AAR (Cha & Chae, EMNLP 2026 Findings): n=16, m=4 on last-layer visual attention
2. VISAGE (Narnaware et al., ECCV 2026, arXiv:2603.25711): alpha=0.5, beta=0.25, delta=1e-6
3. VIG-Sampler (Lee et al., arXiv:2608.26580): gamma=1.0, lambda=3.0
4. StepRefine (Xu et al., NeurIPS 2026, official steprefine/core.py + Dream-VL 1-token shift)
5. VRCD (Yuan et al., NeurIPS 2026, official vrcd math): alpha=1.5, lambda=2.0
6. VIGOR (Chen et al., NeurIPS 2026, official Eq. 7 + masked visual token ablation)
7. VRCD + VPO (gamma=0.25): log-space orthogonal composition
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
from typing import Dict, Optional

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

warnings.filterwarnings("ignore")

sys.path.insert(0, _vpo_cfg.STEPREFINE_REPO)
from steprefine.core import SpikeDetector, StepRefineConfig, masked_entropy, refine_logits

from experiments.run_lladav_baselines import (
    build_visual_redundancy_matrix,
    vrcd_confweighted_avg_redundancy,
)
from experiments.run_dreamvl_chair import load_done, prepare_dream_inputs

MODEL_DIR = _vpo_cfg.DREAM_VL_MODEL
PARQUET = _vpo_cfg.COCO_PARQUET
MANIFEST = _vpo_cfg.MANIFEST_200
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_dream")
PROMPT = "Describe this image in detail."

PRESET_CONFIGS = {
    "dream_base_check":   dict(method="base"),
    "dream_aar":          dict(method="aar", aar_n=16, aar_m=4),
    "dream_visage":       dict(method="visage", visage_alpha=0.5, visage_beta=0.25, visage_delta=1e-6),
    "dream_vig_sampler":  dict(method="vig_sampler", vig_gamma=1.0, vig_lam=3.0),
    "dream_steprefine":   dict(method="steprefine", sr_window=16, sr_k=1.5),
    "dream_vrcd":         dict(method="vrcd", vrcd_alpha=1.5, vrcd_lam=2.0, gamma_vpo=0.0),
    "dream_vigor":        dict(method="vigor"),
    "dream_vrcd_vpo_0.25": dict(method="vrcd", vrcd_alpha=1.5, vrcd_lam=2.0, gamma_vpo=0.25),
}


def install_dream_last_layer_attn_capture(model):
    """Wrap ONLY the final DreamVL attention layer to capture post-softmax attention from
    shifted response query positions (p_len - 1 .. p_len + gen_length - 2) to visual keys."""
    attn_layer = model.model.layers[-1].self_attn
    mod = sys.modules[attn_layer.__class__.__module__]
    apply_mrope = mod.apply_multimodal_rotary_pos_emb
    repeat_kv = mod.repeat_kv

    attn_state = {
        "enabled": False,
        "vis_indices": None,  # 1D LongTensor of visual token positions in sequence
        "q_start": 0,         # p_len - 1 (Dream 1-token shift!)
        "gen_length": 128,
        "vis_attn": None,     # [H, gen_length, num_vis] float32
    }

    orig_forward = attn_layer.forward

    def wrapped_forward(
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings=None,
    ):
        if not attn_state["enabled"]:
            return orig_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        bsz, q_len, _ = hidden_states.size()
        query_states = attn_layer.q_proj(hidden_states)
        key_states = attn_layer.k_proj(hidden_states)
        value_states = attn_layer.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, attn_layer.num_heads, attn_layer.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, attn_layer.num_key_value_heads, attn_layer.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, attn_layer.num_key_value_heads, attn_layer.head_dim).transpose(1, 2)

        if position_embeddings is None:
            cos, sin = attn_layer.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_mrope(query_states, key_states, cos, sin, attn_layer.mrope_section)

        key_states = repeat_kv(key_states, attn_layer.num_key_value_groups)
        value_states = repeat_kv(value_states, attn_layer.num_key_value_groups)

        # Capture attention from shifted response queries -> visual token keys
        q0 = attn_state["q_start"]
        q1 = q0 + attn_state["gen_length"]
        v_idx = attn_state["vis_indices"]
        q_resp = query_states[:, :, q0:q1, :].float()
        scores = torch.matmul(q_resp, key_states.float().transpose(-2, -1)) / math.sqrt(attn_layer.head_dim)
        probs = F.softmax(scores, dim=-1)
        attn_state["vis_attn"] = probs[0, :, :, v_idx].detach()
        del q_resp, scores, probs

        sdpa_mask = attention_mask
        if query_states.device.type == "cuda" and sdpa_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()
            if isinstance(sdpa_mask, torch.Tensor) and len(sdpa_mask.shape) == 2:
                sdpa_mask = torch.logical_and(
                    sdpa_mask.unsqueeze(1).unsqueeze(-2),
                    sdpa_mask.unsqueeze(1).unsqueeze(-1),
                )

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=sdpa_mask if isinstance(sdpa_mask, torch.Tensor) else None,
            dropout_p=0.0,
            is_causal=False,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, attn_layer.hidden_size)
        attn_output = attn_layer.o_proj(attn_output)
        return attn_output, None, past_key_value

    attn_layer.forward = wrapped_forward
    return attn_state


@torch.no_grad()
def dream_baseline_generate(
    model,
    tokenizer,
    attn_state: Dict,
    full_pack,
    null_pack,
    mask_id: int,
    pad_id: int,
    cfg: Dict,
    gen_length: int = 128,
    steps: int = 64,
    eps: float = 1e-3,
    mask_pad_eos: bool = True,
    cached_full_prefix_embeds: Optional[torch.Tensor] = None,
    cached_full_pos_ids: Optional[torch.Tensor] = None,
    debug_stats: bool = False,
):
    t_start = time.time()
    method = cfg["method"]
    x_full_init, inp_full_init, p_len = full_pack
    x_null_init, inp_null_init, n_len = null_pack
    device = x_full_init.device
    embed_fn = model.get_input_embeddings()
    embed_weight = embed_fn.weight
    mask_embed = embed_fn(torch.tensor([[mask_id]], device=device))

    x_full = x_full_init.clone()
    x_null = x_null_init.clone()
    kw_full = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp_full_init.items()}
    kw_null = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp_null_init.items()}

    vis_indices = (x_full_init[0, :p_len] == model.config.image_token_id).nonzero(as_tuple=False).flatten()

    if cached_full_prefix_embeds is not None:
        mask_emb = embed_fn(torch.full((1, gen_length), mask_id, dtype=torch.long, device=device))
        kw_full["inputs_embeds"] = torch.cat([cached_full_prefix_embeds.clone(), mask_emb], dim=1)
        kw_full["pixel_values"] = None

    need_attn = method in ("aar", "visage", "vig_sampler", "vrcd")
    need_null = method == "vrcd" and float(cfg.get("gamma_vpo", 0.0)) != 0.0
    need_ablat = method == "vigor"

    kw_ablat = None
    x_ablat = None

    if method == "steprefine":
        sr_cfg = StepRefineConfig(window=cfg.get("sr_window", 16), k=cfg.get("sr_k", 1.5))
        detector = SpikeDetector(sr_cfg, steps)
        sr_events = []
        forbidden_tuple = tuple(sorted({pad_id, 151644, 151665, 151666, mask_id}))

    timesteps = torch.linspace(1.0, eps, steps + 1, device=device)
    out_prefix_embeds = cached_full_prefix_embeds
    out_pos_ids = cached_full_pos_ids
    nfe_full = 0
    nfe_aux = 0
    diag = []

    for i in range(steps):
        cur_resp_mask = x_full[0, p_len:] == mask_id
        num_mask = int(cur_resp_mask.sum().item())
        if num_mask == 0:
            break

        mi_full = model.prepare_inputs_for_generation(x_full, **kw_full)
        x_in = mi_full.pop("input_ids").clone()
        if out_pos_ids is None and "position_ids" in mi_full and mi_full["position_ids"] is not None:
            out_pos_ids = mi_full["position_ids"].detach().clone()

        if need_attn:
            attn_state["enabled"] = True
            attn_state["vis_indices"] = vis_indices
            attn_state["q_start"] = p_len - 1
            attn_state["gen_length"] = gen_length
            attn_state["vis_attn"] = None

        outputs = model(x_in, **mi_full)
        nfe_full += 1

        if need_attn:
            attn_state["enabled"] = False
            vis_attn = attn_state["vis_attn"]
            attn_state["vis_attn"] = None
            assert vis_attn is not None, "Failed to capture Dream-VL last-layer visual attention!"

        if "inputs_embeds" not in kw_full or kw_full["inputs_embeds"] is None:
            kw_full["inputs_embeds"] = outputs.inputs_embeds
        if out_prefix_embeds is None and outputs.inputs_embeds is not None:
            out_prefix_embeds = outputs.inputs_embeds[:, :p_len, :].detach().clone()
        kw_full = model._update_model_kwargs_for_generation(outputs, kw_full)

        # Initialize masked-image ablation inputs_embeds once prefix embeddings are ready
        if need_ablat and kw_ablat is None:
            ablat_emb = kw_full["inputs_embeds"].clone()
            ablat_emb[0, vis_indices] = mask_embed[0].to(ablat_emb.dtype)
            x_ablat = x_full.clone()
            kw_ablat = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kw_full.items()}
            kw_ablat["inputs_embeds"] = ablat_emb
            kw_ablat["pixel_values"] = None

        logits_full = outputs.logits
        logits_resp = logits_full[0, p_len - 1 : p_len + gen_length - 1, :].float().clone()
        del outputs, logits_full

        # StepRefine: detect spike and run soft-embedding refinement on Dream-VL (exact 1-token shift!)
        if method == "steprefine":
            blk_logits_3d = logits_resp.unsqueeze(0)
            ent_bits = masked_entropy(blk_logits_3d, cur_resp_mask)
            if detector.observe(i, ent_bits):
                resp_view = kw_full["inputs_embeds"][:, p_len:, :].clone()
                saved_full_emb = kw_full["inputs_embeds"].clone()

                def _sr_dream_forward(mod_resp_embeds: torch.Tensor) -> torch.Tensor:
                    nonlocal nfe_aux
                    nfe_aux += 1
                    tmp_emb = saved_full_emb.clone()
                    tmp_emb[:, p_len:, :] = mod_resp_embeds.to(tmp_emb.dtype)
                    mi_sr = model.prepare_inputs_for_generation(x_full, **kw_full)
                    x_sr_in = mi_sr.pop("input_ids").clone()
                    mi_sr["inputs_embeds"] = tmp_emb
                    out_sr = model(x_sr_in, **mi_sr)
                    lg = out_sr.logits[:, p_len - 1 : p_len + gen_length - 1, :].float()
                    del out_sr, tmp_emb
                    return lg

                refined_3d, ev = refine_logits(
                    _sr_dream_forward,
                    resp_view,
                    blk_logits_3d,
                    cur_resp_mask,
                    embed_weight,
                    forbidden_tuple,
                    sr_cfg,
                )
                detector.previous_entropy = ev["entropy_after_bits"]
                sr_events.append({"step": i, **ev})
                logits_resp = refined_3d[0]

        if mask_pad_eos:
            for tid in (pad_id, 151644, 151665, 151666):
                logits_resp[:, tid] = torch.where(cur_resp_mask, -float("inf"), logits_resp[:, tid])
        log_p = F.log_softmax(logits_resp, dim=-1)
        x0 = torch.argmax(log_p, dim=-1)
        lp_x0 = log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)

        t_val = timesteps[i]
        s_val = timesteps[i + 1]
        k = int(num_mask * (1.0 - (s_val / t_val).item())) if i < steps - 1 else num_mask
        k = max(0, min(k, num_mask))
        if k == 0:
            continue

        m_idx = torch.nonzero(cur_resp_mask, as_tuple=False).squeeze(-1)
        n_masked = int(m_idx.numel())
        k_eff = min(k, n_masked)

        if method in ("base", "steprefine"):
            _, top_local = torch.topk(lp_x0[m_idx], k=k_eff)
            top_idx = m_idx[top_local]

        elif method == "aar":
            n_h = min(int(cfg["aar_n"]), vis_attn.shape[0])
            m_v = min(int(cfg["aar_m"]), vis_attn.shape[2])
            a_m = vis_attn[:, m_idx, :].float()  # [H, M, N_vis]
            top_h = torch.topk(a_m, k=n_h, dim=0).values.mean(dim=0)  # [M, N_vis]
            c_vis = torch.topk(top_h, k=m_v, dim=-1).values.mean(dim=-1)  # [M]
            _, top_local = torch.topk(c_vis, k=k_eff)
            top_idx = m_idx[top_local]

        elif method == "visage":
            alpha = float(cfg["visage_alpha"])
            beta = float(cfg["visage_beta"])
            delta = float(cfg["visage_delta"])
            a_m = vis_attn[:, m_idx, :].float()  # [H, M, N_vis]
            n_vis = a_m.shape[-1]
            z = a_m.sum(dim=-1, keepdim=True) + delta
            a_tilde = (a_m + delta / float(n_vis)) / z
            h_head = -(a_tilde * torch.log(a_tilde.clamp_min(1e-12))).sum(dim=-1)
            h_sorted, _ = torch.sort(h_head, dim=0)
            q_idx = max(0, min(h_head.shape[0] - 1, math.ceil(beta * h_head.shape[0]) - 1))
            h_i = h_sorted[q_idx]
            c_i = torch.exp(lp_x0[m_idx].double()).float()
            scores = c_i * torch.pow(1.0 + h_i, -alpha)
            _, top_local = torch.topk(scores, k=k_eff)
            top_idx = m_idx[top_local]

        elif method == "vig_sampler":
            vig_gamma = float(cfg["vig_gamma"])
            vig_lam = float(cfg["vig_lam"])
            a_avg = vis_attn.mean(dim=0)[m_idx].float()  # [M, N_vis]
            m_mass = a_avg.sum(dim=-1)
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
                q_sc = r_score.clone() if step_sel == 0 else r_score - (vig_lam / float(step_sel)) * sim_sum
                q_sc = q_sc.masked_fill(~avail, -float("inf"))
                best_local = int(torch.argmax(q_sc).item())
                chosen.append(best_local)
                avail[best_local] = False
                sim_sum = sim_sum + g_mat[:, best_local]
            top_idx = m_idx[torch.tensor(chosen, dtype=torch.long, device=device)]

        elif method == "vrcd":
            gamma_vpo = float(cfg.get("gamma_vpo", 0.0))
            vrcd_alpha = float(cfg["vrcd_alpha"])
            vrcd_lam = float(cfg["vrcd_lam"])
            if need_null:
                mi_null = model.prepare_inputs_for_generation(x_null, **kw_null)
                xn_in = mi_null.pop("input_ids").clone()
                out_null = model(xn_in, **mi_null)
                nfe_aux += 1
                if "inputs_embeds" not in kw_null or kw_null["inputs_embeds"] is None:
                    kw_null["inputs_embeds"] = out_null.inputs_embeds
                kw_null = model._update_model_kwargs_for_generation(out_null, kw_null)
                logits_null = out_null.logits[0, n_len - 1 : n_len + gen_length - 1, :].float()
                del out_null
                if mask_pad_eos:
                    for tid in (pad_id, 151644, 151665, 151666):
                        logits_null[:, tid] = torch.where(cur_resp_mask, -float("inf"), logits_null[:, tid])
                log_p_null = F.log_softmax(logits_null, dim=-1)
                lpn_x0 = log_p_null.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                base_score = lp_x0[m_idx] + gamma_vpo * (lp_x0[m_idx] - lpn_x0[m_idx])
            else:
                base_score = lp_x0[m_idx]

            w_cand = min(n_masked, max(k_eff, int(math.ceil(vrcd_lam * k_eff))))
            _, cand_local = torch.topk(base_score, k=w_cand)
            cand_rel = m_idx[cand_local]
            attn_ci = vis_attn.mean(dim=0)[cand_rel].float()
            red_mat, vis_mask = build_visual_redundancy_matrix(attn_ci)
            conf_cand = torch.exp(lp_x0[cand_rel].double()).float()
            avg_red = vrcd_confweighted_avg_redundancy(conf_cand, red_mat, vis_mask)
            final_score = base_score[cand_local] - vrcd_alpha * torch.log1p(avg_red)
            _, sel_in_cand = torch.topk(final_score, k=k_eff)
            top_idx = cand_rel[sel_in_cand]

        elif method == "vigor":
            mi_ab = model.prepare_inputs_for_generation(x_ablat, **kw_ablat)
            xa_in = mi_ab.pop("input_ids").clone()
            out_ab = model(xa_in, **mi_ab)
            nfe_aux += 1
            kw_ablat = model._update_model_kwargs_for_generation(out_ab, kw_ablat)
            logits_ab = out_ab.logits[0, p_len - 1 : p_len + gen_length - 1, :].float()
            del out_ab
            if mask_pad_eos:
                for tid in (pad_id, 151644, 151665, 151666):
                    logits_ab[:, tid] = torch.where(cur_resp_mask, -float("inf"), logits_ab[:, tid])
            p_img = F.softmax(logits_resp.double(), dim=-1)
            p_noimg = F.softmax(logits_ab.double(), dim=-1)
            c_img = p_img.gather(-1, x0.unsqueeze(-1)).squeeze(-1)[m_idx]
            c_noimg = p_noimg.gather(-1, x0.unsqueeze(-1)).squeeze(-1)[m_idx]
            eps_v = 1e-8
            vigor_s = (c_img - c_noimg) + (torch.log(c_img.clamp_min(eps_v)) - torch.log(c_noimg.clamp_min(eps_v)))
            _, top_local = torch.topk(vigor_s, k=k_eff)
            top_idx = m_idx[top_local]
        else:
            raise ValueError(f"Unknown method: {method}")

        sel_toks = x0[top_idx]
        sel_embs = embed_fn(sel_toks)
        x_full[0, p_len + top_idx] = sel_toks
        kw_full["inputs_embeds"][0, p_len + top_idx] = sel_embs
        if need_null:
            x_null[0, n_len + top_idx] = sel_toks
            kw_null["inputs_embeds"][0, n_len + top_idx] = sel_embs
        if need_ablat:
            x_ablat[0, p_len + top_idx] = sel_toks
            kw_ablat["inputs_embeds"][0, p_len + top_idx] = sel_embs

    raw_ids = x_full[0, p_len:].tolist()
    stop_ids = {pad_id, tokenizer.eos_token_id}
    for sp in ("<|im_end|>", "<|dlm_pad|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)
    stop_pos = len(raw_ids)
    for j, tid in enumerate(raw_ids):
        if tid in stop_ids:
            stop_pos = j
            break
    out_ids = raw_ids[:stop_pos]
    clean_ids = [tid for tid in out_ids if tid != mask_id]
    text = tokenizer.decode(clean_ids, skip_special_tokens=True).strip()

    res = {
        "text": text,
        "stop_pos": stop_pos,
        "num_tokens": len(clean_ids),
        "elapsed_s": round(time.time() - t_start, 3),
        "nfe_full": nfe_full,
        "nfe_aux": nfe_aux,
        "p_len": p_len,
    }
    if method == "steprefine":
        res["sr_n_events"] = len(sr_events)
        res["sr_total_rounds"] = sum(e["rounds_done"] for e in sr_events)
    return res, out_prefix_embeds, out_pos_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n_images", type=int, default=200)
    ap.add_argument("--gen_length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out_dir", default=RESULTS_DIR)
    ap.add_argument("--verify_only", action="store_true")
    ap.add_argument("--verify_n", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.manifest) as f:
        manifest = json.load(f)[: args.n_images]

    tbl = pq.read_table(PARQUET, columns=["image"])
    img_bytes_map = {
        item["file_name"]: tbl["image"][item["parquet_row"]].as_py()["bytes"] for item in manifest
    }
    del tbl

    print(f"Loading Dream-VL-7B from {MODEL_DIR}...", flush=True)
    t0 = time.time()
    model = AutoModel.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    tok = processor.tokenizer
    attn_state = install_dream_last_layer_attn_capture(model)
    print(f"Loaded in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    if args.verify_only:
        for vi in range(min(args.verify_n, len(manifest))):
            item = manifest[vi]
            img = Image.open(io.BytesIO(img_bytes_map[item["file_name"]])).convert("RGB")
            full_p, null_p, mid, pid = prepare_dream_inputs(model, processor, img, PROMPT, args.gen_length, "cuda:0")
            pref_e, pos_i = None, None
            print(f"=== Dream Verify [{vi}] {item['file_name']} ===", flush=True)
            for cfg_name in args.configs:
                torch.cuda.reset_peak_memory_stats()
                res, pref_e, pos_i = dream_baseline_generate(
                    model, tok, attn_state, full_p, null_p, mid, pid, PRESET_CONFIGS[cfg_name],
                    gen_length=args.gen_length, steps=args.steps, mask_pad_eos=True,
                    cached_full_prefix_embeds=pref_e, cached_full_pos_ids=pos_i, debug_stats=True,
                )
                vram = torch.cuda.max_memory_allocated() / 1e9
                extra = f" | sr={res.get('sr_n_events', 0)}/{res.get('sr_total_rounds', 0)}" if "steprefine" in cfg_name else ""
                print(
                    f"  [{cfg_name:20s}] {res['elapsed_s']:5.2f}s | nfe={res['nfe_full']}+{res['nfe_aux']} | "
                    f"tok={res['num_tokens']:3d} | VRAM={vram:.2f}GB{extra}",
                    flush=True,
                )
                if vi == 0:
                    print(f"      text: {res['text'][:180]}", flush=True)
        return

    out_paths = {c: os.path.join(args.out_dir, f"{c}.jsonl") for c in args.configs}
    done_sets = {c: load_done(out_paths[c]) for c in args.configs}
    for c in args.configs:
        print(f"Dream baseline {c}: {len(done_sets[c])}/{len(manifest)} done -> {out_paths[c]}", flush=True)

    fhs = {c: open(out_paths[c], "a", buffering=1) for c in args.configs}
    t_glob = time.time()
    done_cnt = 0
    total_todo = sum(1 for item in manifest if any(item["file_name"] not in done_sets[c] for c in args.configs))
    try:
        for idx, item in enumerate(manifest):
            fn = item["file_name"]
            pending = [c for c in args.configs if fn not in done_sets[c]]
            if not pending:
                continue
            img = Image.open(io.BytesIO(img_bytes_map[fn])).convert("RGB")
            full_p, null_p, mid, pid = prepare_dream_inputs(model, processor, img, PROMPT, args.gen_length, "cuda:0")
            pref_e, pos_i = None, None
            for cfg_name in pending:
                res, pref_e, pos_i = dream_baseline_generate(
                    model, tok, attn_state, full_p, null_p, mid, pid, PRESET_CONFIGS[cfg_name],
                    gen_length=args.gen_length, steps=args.steps, mask_pad_eos=True,
                    cached_full_prefix_embeds=pref_e, cached_full_pos_ids=pos_i,
                )
                fhs[cfg_name].write(json.dumps({"idx": idx, "file_name": fn, "config": cfg_name, **res}, ensure_ascii=False) + "\n")
                done_sets[cfg_name].add(fn)
            del full_p, null_p, pref_e, pos_i
            torch.cuda.empty_cache()
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == 1 or done_cnt == total_todo:
                dt = time.time() - t_glob
                rate = dt / done_cnt
                eta = rate * (total_todo - done_cnt)
                print(
                    f"[DreamBaselines {idx+1:3d}/{len(manifest)} | todo {done_cnt}/{total_todo}] "
                    f"elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m",
                    flush=True,
                )
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()
    print("ALL DREAM BASELINES DONE!", flush=True)


if __name__ == "__main__":
    main()
