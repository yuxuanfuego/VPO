#!/usr/bin/env bash
# Reproduce LLaDA-V-8B AMBER-Generative (N=1,004) & AMBER-Discriminative (14,216 Qs).
set -euo pipefail

export VPO_OUTPUT_DIR="${VPO_OUTPUT_DIR:-./outputs}"

echo "[1/3] Running LLaDA-V-8B on AMBER-Generative (Fast-dLLM)..."
python experiments/run_lladav_amber.py \
    --configs amber_base amber_what_0.5 amber_aar amber_visage amber_vig_sampler \
              amber_steprefine amber_vrcd amber_vigor amber_vpo_0.25 amber_vpo_0.35 amber_vrcd_vpo_0.25

echo "[2/3] Running LLaDA-V-8B on AMBER-Generative (Exact Uncached)..."
python experiments/run_lladav_amber_exact.py --configs amber_base_exact amber_vpo_0.25_exact

echo "[3/3] Running LLaDA-V-8B on AMBER-Discriminative (14,216 Qs)..."
python experiments/run_lladav_amber_disc.py --configs amber_disc_base amber_disc_vpo_0.25 amber_disc_vrcd_vpo_0.25

echo "[Eval] Computing AMBER-Gen paired bootstrap significance..."
python eval/eval_amber_bootstrap.py
