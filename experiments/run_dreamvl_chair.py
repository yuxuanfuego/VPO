"""Resumable CHAIR runner for Dream-org/Dream-VL-7B (Qwen2-ViT + Dream-7B family).

Uses exact native full bidirectional attention (use_cache=False) with Dream's
1-token-shifted logit alignment and the exact same unified Bayesian Visual-PMI
rule as LLaDA-V:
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
import time
import warnings

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

warnings.filterwarnings("ignore")

MODEL_DIR = _vpo_cfg.DREAM_VL_MODEL
PARQUET = _vpo_cfg.COCO_PARQUET
MANIFEST = _vpo_cfg.MANIFEST_200
RESULTS_DIR = str(_vpo_cfg.OUTPUT_DIR / "results_dream")
PROMPT = "Describe this image in detail."

PRESET_CONFIGS = {
    "dream_base":      dict(use_what=False, gamma_what=0.0,  use_when=False, gamma_when=0.0),
    "dream_anti_0.5":  dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=-0.5),
    "dream_what_0.5":  dict(use_what=True,  gamma_what=0.5,  use_when=False, gamma_when=0.0),
    "dream_when_0.15": dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.15),
    "dream_when_0.25": dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.25),
    "dream_when_0.35": dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.35),
    "dream_when_0.5":  dict(use_what=False, gamma_what=0.0,  use_when=True,  gamma_when=0.5),
    "dream_both_0.25": dict(use_what=True,  gamma_what=0.25, use_when=True,  gamma_when=0.25),
    "dream_both_0.5":  dict(use_what=True,  gamma_what=0.5,  use_when=True,  gamma_when=0.5),
}


def prepare_dream_inputs(model, processor, image: Image.Image, prompt_text: str, gen_length: int, device: str):
    image = image.convert("RGB")
    mask_id = model.config.mask_token_id
    pad_id = model.config.pad_token_id

    # Full multimodal prompt
    msg_full = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    txt_full = processor.apply_chat_template(msg_full, tokenize=False, add_generation_prompt=True)
    inp_full = processor(text=[txt_full], images=[image], padding=True, return_tensors="pt").to(device)
    ids_full = inp_full.pop("input_ids")
    p_len = ids_full.shape[1]
    pad_toks = torch.full((1, gen_length), mask_id, dtype=torch.long, device=device)
    x_full = torch.cat([ids_full, pad_toks], dim=1)
    if "attention_mask" in inp_full and inp_full["attention_mask"] is not None:
        inp_full["attention_mask"] = torch.cat(
            [inp_full["attention_mask"], torch.ones((1, gen_length), dtype=inp_full["attention_mask"].dtype, device=device)],
            dim=1,
        )
    inp_full["use_cache"] = False
    inp_full["past_key_values"] = None
    inp_full["cache_position"] = None
    inp_full["prompt_length"] = p_len - 1
    inp_full["total_sequence_length"] = x_full.shape[1]

    # Null text-only prompt (drop image completely!)
    msg_null = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
    txt_null = processor.apply_chat_template(msg_null, tokenize=False, add_generation_prompt=True)
    inp_null = processor.tokenizer([txt_null], padding=True, return_tensors="pt").to(device)
    ids_null = inp_null.pop("input_ids")
    n_len = ids_null.shape[1]
    x_null = torch.cat([ids_null, pad_toks.clone()], dim=1)
    if "attention_mask" in inp_null and inp_null["attention_mask"] is not None:
        inp_null["attention_mask"] = torch.cat(
            [inp_null["attention_mask"], torch.ones((1, gen_length), dtype=inp_null["attention_mask"].dtype, device=device)],
            dim=1,
        )
    inp_null["use_cache"] = False
    inp_null["past_key_values"] = None
    inp_null["cache_position"] = None
    inp_null["prompt_length"] = n_len - 1
    inp_null["total_sequence_length"] = x_null.shape[1]

    # Pre-run step 0 inputs_embeds preparation via prepare_inputs + embed cache check
    return (x_full, inp_full, p_len), (x_null, inp_null, n_len), mask_id, pad_id


@torch.no_grad()
def dream_vpo_generate(
    model,
    tokenizer,
    full_pack,
    null_pack,
    mask_id: int,
    pad_id: int,
    gen_length: int = 128,
    steps: int = 64,
    eps: float = 1e-3,
    use_what: bool = False,
    gamma_what: float = 0.0,
    use_when: bool = False,
    gamma_when: float = 0.0,
    beta: float = 0.1,
    eos_penalty: float = 0.0,
    mask_pad_eos: bool = False,
    record_trace: bool = True,
    cached_full_prefix_embeds: torch.Tensor = None,
    cached_full_pos_ids: torch.Tensor = None,
):
    t_start = time.time()
    x_full_init, inp_full_init, p_len = full_pack
    x_null_init, inp_null_init, n_len = null_pack
    device = x_full_init.device
    embed_fn = model.get_input_embeddings()

    x_full = x_full_init.clone()
    x_null = x_null_init.clone()
    kw_full = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp_full_init.items()}
    kw_null = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp_null_init.items()}

    if cached_full_prefix_embeds is not None:
        mask_emb = embed_fn(torch.full((1, gen_length), mask_id, dtype=torch.long, device=device))
        kw_full["inputs_embeds"] = torch.cat([cached_full_prefix_embeds.clone(), mask_emb], dim=1)
        kw_full["pixel_values"] = None

    timesteps = torch.linspace(1.0, eps, steps + 1, device=device)
    log_beta = math.log(beta) if beta > 0 else -1e9
    need_null = use_what or use_when or record_trace

    trace_step = [-1] * gen_length
    trace_rho = [0.0] * gen_length
    trace_log_p = [0.0] * gen_length
    trace_log_p_null = [0.0] * gen_length
    trace_delta = [0.0] * gen_length
    trace_ent_p = [0.0] * gen_length
    trace_ent_null = [0.0] * gen_length
    trace_score = [0.0] * gen_length
    trace_x0_orig = [-1] * gen_length

    out_prefix_embeds = cached_full_prefix_embeds
    out_pos_ids = cached_full_pos_ids

    for i in range(steps):
        cur_resp_mask = (x_full[0, p_len:] == mask_id)
        num_mask = int(cur_resp_mask.sum().item())
        if num_mask == 0:
            break

        # Full forward
        mi_full = model.prepare_inputs_for_generation(x_full, **kw_full)
        x_in = mi_full.pop("input_ids").clone()
        if out_pos_ids is None and "position_ids" in mi_full and mi_full["position_ids"] is not None:
            out_pos_ids = mi_full["position_ids"].detach().clone()
        outputs = model(x_in, **mi_full)
        if "inputs_embeds" not in kw_full or kw_full["inputs_embeds"] is None:
            kw_full["inputs_embeds"] = outputs.inputs_embeds
        if out_prefix_embeds is None and outputs.inputs_embeds is not None:
            out_prefix_embeds = outputs.inputs_embeds[:, :p_len, :].detach().clone()
        kw_full = model._update_model_kwargs_for_generation(outputs, kw_full)

        # Dream 1-token logit shift! logits[:, j] predicts x[:, j]
        logits_full = outputs.logits
        logits_resp = logits_full[0, p_len - 1 : p_len + gen_length - 1, :].float()
        del outputs, logits_full
        t_val = timesteps[i]
        s_val = timesteps[i + 1]
        if mask_pad_eos:
            for tid in (pad_id, 151644, 151665, 151666):
                logits_resp[:, tid] = torch.where(cur_resp_mask, -float("inf"), logits_resp[:, tid])
        elif eos_penalty != 0.0:
            pen = eos_penalty * math.log(max(1e-6, 1.0 - float(t_val.item()) + eps))
            logits_resp[:, pad_id] = torch.where(cur_resp_mask, logits_resp[:, pad_id] + pen, logits_resp[:, pad_id])
        log_p = F.log_softmax(logits_resp, dim=-1)

        if need_null:
            mi_null = model.prepare_inputs_for_generation(x_null, **kw_null)
            xn_in = mi_null.pop("input_ids").clone()
            out_null = model(xn_in, **mi_null)
            if "inputs_embeds" not in kw_null or kw_null["inputs_embeds"] is None:
                kw_null["inputs_embeds"] = out_null.inputs_embeds
            kw_null = model._update_model_kwargs_for_generation(out_null, kw_null)
            logits_null = out_null.logits[0, n_len - 1 : n_len + gen_length - 1, :].float()
            del out_null
            if mask_pad_eos:
                for tid in (pad_id, 151644, 151665, 151666):
                    logits_null[:, tid] = torch.where(cur_resp_mask, -float("inf"), logits_null[:, tid])
            elif eos_penalty != 0.0:
                logits_null[:, pad_id] = torch.where(cur_resp_mask, logits_null[:, pad_id] + pen, logits_null[:, pad_id])
            log_p_null = F.log_softmax(logits_null, dim=-1)
            delta = log_p - log_p_null
        else:
            log_p_null = None
            delta = None

        # WHAT: greedy token selection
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

        # WHEN: unmask ordering score
        if use_when and gamma_when != 0.0:
            score = lp_x0 + gamma_when * d_x0
        else:
            score = lp_x0

        k = int(num_mask * (1.0 - (s_val / t_val).item())) if i < steps - 1 else num_mask
        k = max(0, min(k, num_mask))
        if k > 0:
            score_masked = torch.where(cur_resp_mask, score, -float("inf"))
            _, top_idx = torch.topk(score_masked, k=k)
            sel_toks = x0[top_idx]
            sel_embs = embed_fn(sel_toks)

            x_full[0, p_len + top_idx] = sel_toks
            kw_full["inputs_embeds"][0, p_len + top_idx] = sel_embs
            if need_null:
                x_null[0, n_len + top_idx] = sel_toks
                kw_null["inputs_embeds"][0, n_len + top_idx] = sel_embs

            if record_trace:
                p_sel = log_p[top_idx].exp()
                ent_p_sel = -(p_sel * log_p[top_idx].clamp(min=-100.0)).sum(dim=-1)
                if need_null:
                    pn_sel = log_p_null[top_idx].exp()
                    ent_n_sel = -(pn_sel * log_p_null[top_idx].clamp(min=-100.0)).sum(dim=-1)
                else:
                    ent_n_sel = torch.zeros_like(ent_p_sel)
                rho_val = i / max(1, steps - 1)
                for m_i in range(k):
                    gi = int(top_idx[m_i].item())
                    trace_step[gi] = i
                    trace_rho[gi] = round(rho_val, 4)
                    trace_log_p[gi] = round(float(lp_x0[gi].item()), 4)
                    trace_log_p_null[gi] = round(float(lpn_x0[gi].item()), 4)
                    trace_delta[gi] = round(float(d_x0[gi].item()), 4)
                    trace_ent_p[gi] = round(float(ent_p_sel[m_i].item()), 4)
                    trace_ent_null[gi] = round(float(ent_n_sel[m_i].item()), 4)
                    trace_score[gi] = round(float(score[gi].item()), 4)
                    trace_x0_orig[gi] = int(x0_orig[gi].item())

    raw_ids = x_full[0, p_len:].tolist()
    # Trim at first EOS / <|im_end|> / pad_token_id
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
    elapsed = time.time() - t_start

    res = {
        "text": text,
        "token_ids": out_ids,
        "token_strs": [tokenizer.decode([tid], skip_special_tokens=False) for tid in out_ids],
        "stop_pos": stop_pos,
        "num_tokens": len(clean_ids),
        "elapsed_s": round(elapsed, 3),
        "p_len": p_len,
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
            "flipped": [
                1 if (trace_x0_orig[j] != -1 and trace_x0_orig[j] != out_ids[j]) else 0
                for j in range(stop_pos)
            ],
        }
    return res, out_prefix_embeds, out_pos_ids


def load_done(path):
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
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n_images", type=int, default=200)
    ap.add_argument("--gen_length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--eos_penalty", type=float, default=0.0)
    ap.add_argument("--mask_pad_eos", action="store_true")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out_dir", default=RESULTS_DIR)
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.manifest) as f:
        manifest = json.load(f)[: args.n_images]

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
    print(f"Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    tbl = pq.read_table(PARQUET, columns=["image"])
    img_bytes_map = {item["file_name"]: tbl["image"][item["parquet_row"]].as_py()["bytes"] for item in manifest}
    del tbl

    if args.verify_only:
        item = manifest[0]
        img = Image.open(io.BytesIO(img_bytes_map[item["file_name"]])).convert("RGB")
        full_p, null_p, mid, pid = prepare_dream_inputs(model, processor, img, PROMPT, args.gen_length, "cuda:0")
        print(f"Image {item['file_name']} size={img.size} p_len={full_p[2]} n_len={null_p[2]} mask_id={mid} pad_id={pid}", flush=True)
        # First verify against official model.diffusion_generate
        msg_o = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        txt_o = processor.apply_chat_template(msg_o, tokenize=False, add_generation_prompt=True)
        inp_o = processor(text=[txt_o], images=[img], padding=True, return_tensors="pt").to("cuda:0")
        ids_o = inp_o.pop("input_ids")
        out_o = model.diffusion_generate(
            ids_o, max_new_tokens=args.gen_length, steps=args.steps,
            temperature=0.0, alg="maskgit_plus", alg_temp=0, use_cache=False,
            return_dict_in_generate=True, **inp_o
        )
        print("[OFFICIAL]:", repr(tok.decode(out_o.sequences[0, ids_o.shape[1]:].tolist(), skip_special_tokens=True)[:240]), flush=True)
        print("[OFFICIAL raw[:15]]:", out_o.sequences[0, ids_o.shape[1]:ids_o.shape[1]+15].tolist(), flush=True)
        pref_e, pos_i = None, None
        for cfg in args.configs:
            res, pref_e, pos_i = dream_vpo_generate(
                model, tok, full_p, null_p, mid, pid,
                gen_length=args.gen_length, steps=args.steps, beta=args.beta,
                eos_penalty=args.eos_penalty, mask_pad_eos=args.mask_pad_eos,
                cached_full_prefix_embeds=pref_e, cached_full_pos_ids=pos_i,
                **PRESET_CONFIGS[cfg],
            )
            print(f"[{cfg:16s} | {res['elapsed_s']:4.2f}s | tok={res['num_tokens']:3d}] {res['text'][:240]}", flush=True)
        print(f"Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        return

    out_paths = {c: os.path.join(args.out_dir, f"{c}.jsonl") for c in args.configs}
    done_sets = {c: load_done(out_paths[c]) for c in args.configs}
    for c in args.configs:
        print(f"Config {c}: {len(done_sets[c])}/{len(manifest)} done -> {out_paths[c]}", flush=True)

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
            for cfg in pending:
                res, pref_e, pos_i = dream_vpo_generate(
                    model, tok, full_p, null_p, mid, pid,
                    gen_length=args.gen_length, steps=args.steps, beta=args.beta,
                    eos_penalty=args.eos_penalty, mask_pad_eos=args.mask_pad_eos,
                    cached_full_prefix_embeds=pref_e, cached_full_pos_ids=pos_i,
                    **PRESET_CONFIGS[cfg],
                )
                fhs[cfg].write(json.dumps({"idx": idx, "file_name": fn, "config": cfg, **res}, ensure_ascii=False) + "\n")
                done_sets[cfg].add(fn)
            del full_p, null_p, pref_e, pos_i
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == 1 or done_cnt == total_todo:
                dt = time.time() - t_glob
                rate = dt / done_cnt
                eta = rate * (total_todo - done_cnt)
                print(f"[{idx+1:3d}/{len(manifest)} | todo {done_cnt}/{total_todo}] {fn} | elapsed={dt/60:.1f}m | avg={rate:.1f}s/img | ETA={eta/60:.1f}m", flush=True)
    finally:
        for fh in fhs.values():
            fh.close()
        torch.cuda.empty_cache()
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
