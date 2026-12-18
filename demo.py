#!/usr/bin/env python3
"""Minimal single-image demo comparing Base confidence decoding vs. Visual-PMI Ordering (VPO).

Usage:
    python demo.py --image path/to/image.jpg --gamma 0.35
    python demo.py --image path/to/image.jpg --model GSAI-ML/LLaDA-V --prompt "Describe this image in detail."
"""
import argparse
import numpy as np
from PIL import Image

from vpo import LLADA_V_MODEL, build_prompt_embeds, load_llada_v, vpo_generate


def parse_args():
    parser = argparse.ArgumentParser(description="Compare Base vs. VPO on a single image with LLaDA-V-8B.")
    parser.add_argument("--image", type=str, required=True, help="Path to an input image.")
    parser.add_argument("--model", type=str, default=LLADA_V_MODEL, help="HuggingFace repo ID or local checkpoint dir.")
    parser.add_argument("--prompt", type=str, default="Describe this image in detail.", help="Instruction prompt.")
    parser.add_argument("--gamma", type=float, default=0.35, help="Visual-PMI ordering weight (recommended: 0.25-0.35).")
    parser.add_argument("--gen_length", type=int, default=128, help="Maximum generation length L.")
    parser.add_argument("--steps", type=int, default=64, help="Denoising steps S.")
    parser.add_argument("--block_length", type=int, default=128, help="Block length B (128 = global diffusion).")
    parser.add_argument("--no_fast_dllm", action="store_true", help="Disable Fast-dLLM prefix KV caching (exact mode).")
    parser.add_argument("--device", type=str, default="cuda:0", help="Target torch device.")
    return parser.parse_args()


def summarize_early_pmi(trace: dict, rho_cutoff: float = 0.20) -> float:
    rhos = trace.get("rho", [])
    deltas = trace.get("delta", [])
    early = [d for r, d in zip(rhos, deltas) if 0.0 <= r <= rho_cutoff]
    return float(np.mean(early)) if early else 0.0


def main():
    args = parse_args()
    image = Image.open(args.image).convert("RGB")

    print(f"Loading LLaDA-V from: {args.model} (fast_dllm={not args.no_fast_dllm})")
    tokenizer, model, image_processor, _ = load_llada_v(
        args.model, device=args.device, use_fast_dllm=not args.no_fast_dllm
    )

    full_embeds, null_embeds, vis_span = build_prompt_embeds(
        model, tokenizer, image_processor, image, prompt_text=args.prompt, device=args.device
    )

    common = dict(
        steps=args.steps,
        gen_length=args.gen_length,
        block_length=args.block_length,
        use_fast_dllm=not args.no_fast_dllm,
        record_trace=True,
    )

    base_out = vpo_generate(
        model, tokenizer, full_embeds, null_embeds,
        use_what=False, use_when=False, gamma_when=0.0, **common
    )
    vpo_out = vpo_generate(
        model, tokenizer, full_embeds, null_embeds,
        use_what=False, use_when=True, gamma_when=args.gamma, **common
    )

    print("\n" + "=" * 72)
    print(f"[Base | Confidence Ordering]  ({base_out['elapsed_s']:.2f}s | early Δ̄={summarize_early_pmi(base_out['trace']):+.2f})")
    print("-" * 72)
    print(base_out["text"])
    print("\n" + "=" * 72)
    print(f"[VPO  | γ={args.gamma:.2f}, 0% token flips] ({vpo_out['elapsed_s']:.2f}s | early Δ̄={summarize_early_pmi(vpo_out['trace']):+.2f})")
    print("-" * 72)
    print(vpo_out["text"])
    print("=" * 72)


if __name__ == "__main__":
    main()
