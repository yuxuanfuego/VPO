import copy
import math
import time
import warnings
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

warnings.filterwarnings("ignore")

import llava.model.multimodal_encoder.siglip_encoder as _siglip_mod

FORBIDDEN_TOKENS = [126081, 126080, 126346, 126347]
MASK_ID = 126336
EOT_ID = 126348


def _patch_siglip_local_init():
    def local_load_model(self, device_map=None):
        if self.is_loaded:
            return
        self.vision_tower = _siglip_mod.SigLipVisionModel(self.config)
        del self.vision_tower.vision_model.encoder.layers[-1:]
        self.vision_tower.vision_model.head = nn.Identity()
        self.vision_tower.requires_grad_(False)
        self.is_loaded = True

    _siglip_mod.SigLipVisionTower.load_model = local_load_model


def load_llada_v(model_dir: str, device: str = "cuda:0", use_fast_dllm: bool = True):
    _patch_siglip_local_init()
    from llava.model.builder import load_pretrained_model
    from llava.hooks.fast_dllm_hook import register_fast_dllm_hook

    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_dir, None, "llava_llada", attn_implementation="sdpa", device_map=device
    )
    model.eval()
    vt_w = model.get_vision_tower().vision_tower.vision_model.embeddings.patch_embedding.weight
    assert vt_w.abs().sum().item() > 0, "Vision tower weights appear empty!"
    fast_hook = None
    if use_fast_dllm:
        fast_hook = register_fast_dllm_hook(model)
    return tokenizer, model, image_processor, fast_hook


def build_prompt_embeds(
    model,
    tokenizer,
    image_processor,
    image: Image.Image,
    prompt_text: str = "Describe this image in detail.",
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token

    image = image.convert("RGB")
    image_tensor = process_images([image], image_processor, model.config)
    image_tensor = [x.to(dtype=torch.float16, device=device) for x in image_tensor]

    # Full prompt with <image>
    conv = copy.deepcopy(conv_templates["llava_llada"])
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + prompt_text)
    conv.append_message(conv.roles[1], None)
    prompt_full = conv.get_prompt()
    input_ids = (
        tokenizer_image_token(prompt_full, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        .unsqueeze(0)
        .to(device)
    )
    img_pos = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=False)[0, 0].item()

    with torch.no_grad():
        _, _, _, _, full_embeds, _ = model.prepare_inputs_labels_for_multimodal(
            input_ids, None, None, None, None, image_tensor, ["image"], image_sizes=[image.size]
        )
    full_embeds = full_embeds.to(dtype=torch.float16, device=device)
    num_vis_tokens = full_embeds.shape[1] - (input_ids.shape[1] - 1)
    vis_span = (img_pos, img_pos + num_vis_tokens)

    # Null prompt: drop <image>\n cleanly so sequence has identical text instruction & template
    conv_null = copy.deepcopy(conv_templates["llava_llada"])
    conv_null.append_message(conv_null.roles[0], prompt_text)
    conv_null.append_message(conv_null.roles[1], None)
    prompt_null = conv_null.get_prompt()
    null_ids = tokenizer(prompt_null, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        null_embeds = model.get_model().embed_tokens(null_ids).to(dtype=torch.float16, device=device)

    return full_embeds, null_embeds, vis_span


def _get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer = (
        torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    )
    for i in range(mask_num.size(0)):
        num_transfer[i, : remainder[i]] += 1
    return num_transfer


def _forward_logits(
    model,
    x_embeds: torch.Tensor,
    block_start: int,
    step_in_block: int,
    use_fast_dllm: bool,
    prefix_refresh_interval: int,
    cache_state: Optional[list],
) -> Tuple[torch.Tensor, Optional[list]]:
    if use_fast_dllm:
        if cache_state is None or (step_in_block % prefix_refresh_interval == 0):
            if cache_state is not None:
                cache_state.clear()
            cache_state = None
            new_cache = []
            outputs = model.model(inputs_embeds=x_embeds, fast_dllm_cache=new_cache)
            sliced = [
                (k[:, :, :block_start, :].contiguous(), v[:, :, :block_start, :].contiguous())
                for k, v in new_cache
            ]
            new_cache.clear()
            del new_cache
            hidden = outputs[0][:, block_start:, :]
            logits = model.lm_head(hidden).float()
            del outputs, hidden
            return logits, sliced
        else:
            outputs = model.model(
                inputs_embeds=x_embeds[:, block_start:], fast_dllm_cache=cache_state
            )
            hidden = outputs[0]
            logits = model.lm_head(hidden).float()
            del outputs, hidden
            return logits, cache_state
    else:
        outputs = model.model(inputs_embeds=x_embeds)
        logits = model.lm_head(outputs[0][:, block_start:, :]).float()
        del outputs
        return logits, None


@torch.no_grad()
def vpo_generate(
    model,
    tokenizer,
    full_embeds: torch.Tensor,
    null_embeds: torch.Tensor,
    vis_span: Tuple[int, int],
    gen_length: int = 128,
    steps: int = 64,
    block_length: int = 128,
    use_what: bool = False,
    gamma_what: float = 0.0,
    use_when: bool = False,
    gamma_when: float = 0.0,
    beta: float = 0.1,
    null_mode: str = "drop",  # "drop" | "mask_embed" | "zero_embed" | "none"
    delta_clip: Optional[float] = None,
    use_fast_dllm: bool = True,
    prefix_refresh_interval: int = 16,
    record_trace: bool = True,
    stop_at_eot: bool = True,
    eot_id: int = EOT_ID,
) -> Dict:
    """Unified Bayesian Visual-PMI sampler for LLaDA-V.

    Identity:
        Delta_i(w) = log p(w | V, q, y^(t)) - log p(w | q, y^(t))
        ell_i(w)   = log p(w | V, q, y^(t)) + gamma * Delta_i(w)
    - What: argmax over plausible set V_head(beta) of ell_i(w)
    - When: top-k over masked slots using unnormalized ell_i(x0)
    """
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

    need_null = (null_mode != "none") and (use_what or use_when or record_trace)
    if need_null:
        if null_mode == "drop":
            x_null = torch.cat([null_embeds, resp_embeds.clone()], dim=1)
        elif null_mode == "mask_embed":
            x_null_prefix = full_embeds.clone()
            x_null_prefix[:, vis_span[0] : vis_span[1], :] = mask_embed
            x_null = torch.cat([x_null_prefix, resp_embeds.clone()], dim=1)
        elif null_mode == "zero_embed":
            x_null_prefix = full_embeds.clone()
            x_null_prefix[:, vis_span[0] : vis_span[1], :] = 0.0
            x_null = torch.cat([x_null_prefix, resp_embeds.clone()], dim=1)
        else:
            raise ValueError(f"Unknown null_mode: {null_mode}")

    trace_step = [-1] * gen_length
    trace_rho = [0.0] * gen_length
    trace_log_p = [0.0] * gen_length
    trace_log_p_null = [0.0] * gen_length
    trace_delta = [0.0] * gen_length
    trace_ent_p = [0.0] * gen_length
    trace_ent_null = [0.0] * gen_length
    trace_score = [0.0] * gen_length
    trace_x0_orig = [-1] * gen_length

    found_stop = False
    stop_pos = gen_length
    global_step = 0
    log_beta = math.log(beta) if beta > 0 else -1e9
    nfe_full = 0
    nfe_null = 0

    with torch.amp.autocast("cuda", dtype=torch.float16):
        for b in range(num_blocks):
            b_start_rel = b * block_length
            b_end_rel = (b + 1) * block_length
            if found_stop and stop_pos <= b_start_rel:
                break

            blk_mask_init = resp_ids[:, b_start_rel:b_end_rel] == MASK_ID
            num_transfer = _get_num_transfer_tokens(blk_mask_init, steps_per_block)

            full_cache = None
            null_cache = None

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
                logits_blk = logits_tail[0, :block_length, :]

                for tid in FORBIDDEN_TOKENS:
                    logits_blk[:, tid] = torch.where(cur_blk_mask, -float("inf"), logits_blk[:, tid])

                log_p = F.log_softmax(logits_blk, dim=-1)

                if need_null:
                    if null_mode == "drop":
                        null_b_start = n_len + b_start_rel
                        null_tail, null_cache = _forward_logits(
                            model,
                            x_null,
                            block_start=null_b_start,
                            step_in_block=s,
                            use_fast_dllm=False,
                            prefix_refresh_interval=prefix_refresh_interval,
                            cache_state=None,
                        )
                    else:
                        null_b_start = p_len + b_start_rel
                        # Never hold two large 3.7k-token KV caches simultaneously on 24GB GPU
                        null_tail, null_cache = _forward_logits(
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
                    delta = log_p - log_p_null
                    if delta_clip is not None:
                        delta = delta.clamp(-delta_clip, delta_clip)
                else:
                    log_p_null = None
                    delta = None

                # --- WHAT: token selection ---
                x0_orig = torch.argmax(log_p, dim=-1)
                if use_what and gamma_what != 0.0:
                    max_lp = log_p.max(dim=-1, keepdim=True).values
                    plausible = log_p >= (max_lp + log_beta)
                    guided = torch.where(plausible, log_p + gamma_what * delta, -float("inf"))
                    x0 = torch.argmax(guided, dim=-1)
                else:
                    x0 = x0_orig

                lp_x0 = log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                if need_null:
                    lpn_x0 = log_p_null.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                    d_x0 = delta.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                else:
                    lpn_x0 = torch.zeros_like(lp_x0)
                    d_x0 = torch.zeros_like(lp_x0)

                # --- WHEN: unmask ordering score ---
                if use_when and gamma_when != 0.0:
                    score = lp_x0 + gamma_when * d_x0
                else:
                    score = lp_x0

                valid_mask = cur_blk_mask.clone()
                if found_stop:
                    rel_stop = max(0, min(block_length, stop_pos - b_start_rel))
                    valid_mask[rel_stop:] = False
                if not valid_mask.any():
                    break

                score_masked = torch.where(valid_mask, score, -float("inf"))
                k = int(min(num_transfer[0, s].item(), valid_mask.sum().item()))
                if k <= 0:
                    global_step += 1
                    continue

                _, top_idx = torch.topk(score_masked, k=k)
                sel_tokens = x0[top_idx]
                sel_embeds = embed_fn(sel_tokens.unsqueeze(0)).to(full_embeds.dtype)[0]

                rel_positions = b_start_rel + top_idx
                resp_ids[0, rel_positions] = sel_tokens
                x_full[0, p_len + rel_positions, :] = sel_embeds
                if need_null:
                    null_off = n_len if null_mode == "drop" else p_len
                    x_null[0, null_off + rel_positions, :] = sel_embeds

                if record_trace:
                    p_sel = log_p[top_idx].exp()
                    ent_p_sel = -(p_sel * log_p[top_idx].clamp(min=-100.0)).sum(dim=-1)
                    if need_null:
                        pn_sel = log_p_null[top_idx].exp()
                        ent_n_sel = -(pn_sel * log_p_null[top_idx].clamp(min=-100.0)).sum(dim=-1)
                    else:
                        ent_n_sel = torch.zeros_like(ent_p_sel)

                    rho_val = global_step / max(1, steps - 1)
                    for m_i in range(k):
                        li = int(top_idx[m_i].item())
                        gi = int(b_start_rel + li)
                        trace_step[gi] = global_step
                        trace_rho[gi] = round(rho_val, 4)
                        trace_log_p[gi] = round(float(lp_x0[li].item()), 4)
                        trace_log_p_null[gi] = round(float(lpn_x0[li].item()), 4)
                        trace_delta[gi] = round(float(d_x0[li].item()), 4)
                        trace_ent_p[gi] = round(float(ent_p_sel[m_i].item()), 4)
                        trace_ent_null[gi] = round(float(ent_n_sel[m_i].item()), 4)
                        trace_score[gi] = round(float(score[li].item()), 4)
                        trace_x0_orig[gi] = int(x0_orig[li].item())

                if stop_at_eot:
                    eot_hits = (resp_ids[0] == eot_id).nonzero(as_tuple=False)
                    if eot_hits.numel() > 0:
                        first_eot = int(eot_hits[0, 0].item())
                        if (not found_stop) or (first_eot < stop_pos):
                            stop_pos = first_eot
                            found_stop = True

                global_step += 1

    out_ids = resp_ids[0, :stop_pos].tolist()
    clean_ids = [tid for tid in out_ids if tid != MASK_ID and tid != eot_id]
    text = tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
    elapsed = time.time() - t_start

    result = {
        "text": text,
        "token_ids": out_ids,
        "token_strs": [tokenizer.decode([tid], skip_special_tokens=False) for tid in out_ids],
        "stop_pos": stop_pos,
        "num_tokens": len(clean_ids),
        "elapsed_s": round(elapsed, 3),
        "nfe_full": nfe_full,
        "nfe_null": nfe_null,
        "num_vis_tokens": vis_span[1] - vis_span[0],
    }
    if record_trace:
        result["trace"] = {
            "step": trace_step[:stop_pos],
            "rho": trace_rho[:stop_pos],
            "log_p": trace_log_p[:stop_pos],
            "log_p_null": trace_log_p_null[:stop_pos],
            "delta": trace_delta[:stop_pos],
            "ent_p": trace_ent_p[:stop_pos],
            "ent_null": trace_ent_null[:stop_pos],
            "score": trace_score[:stop_pos],
            "flipped": [
                1 if (trace_x0_orig[i] != -1 and trace_x0_orig[i] != out_ids[i]) else 0
                for i in range(stop_pos)
            ],
        }
    return result

