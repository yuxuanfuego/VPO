"""Visual-PMI Ordering (VPO): Training-free hallucination mitigation for Diffusion MLLMs."""
from vpo.config import (
    DREAM_VL_MODEL,
    LLADA_V_MODEL,
    MMADA_MODEL,
    OUTPUT_DIR,
    REPO_ROOT,
)
from vpo.sampler import (
    build_prompt_embeds,
    load_llada_v,
    vpo_generate,
)

__all__ = [
    "LLADA_V_MODEL",
    "DREAM_VL_MODEL",
    "MMADA_MODEL",
    "OUTPUT_DIR",
    "REPO_ROOT",
    "load_llada_v",
    "build_prompt_embeds",
    "vpo_generate",
]
