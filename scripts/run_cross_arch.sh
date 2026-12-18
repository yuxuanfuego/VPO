#!/usr/bin/env bash
# Reproduce cross-architecture generalization on Dream-VL-7B & MMaDA-8B-MixCoT (Table 2 & App. Table 6).
set -euo pipefail

echo "[1/3] Running Dream-VL-7B on CHAIR-200 (Base, VPO, Anti, What + 2026 baselines & VRCD+VPO)..."
python experiments/run_dreamvl_chair.py --configs base anti_0.5 what_0.5 when_0.25 when_0.35
python experiments/run_dreamvl_baselines.py \
    --configs dream_aar dream_visage dream_vig_sampler dream_steprefine dream_vrcd dream_vigor dream_vrcd_vpo_0.25

echo "[2/3] Running Dream-VL-7B on full AMBER-Generative (N=1,004, exact uncached)..."
python experiments/run_dreamvl_amber.py \
    --configs dream_amber_base dream_amber_vpo_0.25 dream_amber_vrcd dream_amber_vigor dream_amber_vrcd_vpo_0.25

echo "[3/3] Running MMaDA-8B-MixCoT on CHAIR-200 (B=32 official semi-AR)..."
python experiments/run_mmada_chair.py \
    --configs base anti_0.5 what_0.5 when_0.25 when_0.35 --block_length 32 --allow_eos
