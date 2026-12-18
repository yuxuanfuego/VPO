#!/usr/bin/env bash
# Reproduce causal ladder (Random), 2x2 VPO vs. VIGOR ablation, step/stride sensitivity,
# Mistral-7B fluency PPL, dual VLM-as-a-Judge, and mechanism-shift analytics.
set -euo pipefail

echo "[1/4] Running 4-level causal ladder (Random) & orthogonal 2x2 VPO vs. VIGOR ablation..."
python experiments/run_lladav_ablations.py --configs b128_random_order b128_drop_puregain b128_mask_vpo_0.35

echo "[2/4] Running denoising-step sensitivity (S=32, 64, 128) & Stride-2 ablation..."
python experiments/run_lladav_step_stride.py

echo "[3/4] Running Mistral-7B corpus PPL + Qwen2.5-VL-3B & Qwen3-VL-4B blind VLM-as-a-Judge..."
python eval/eval_fluency_and_judge.py
python eval/eval_qwen3vl_judge.py

echo "[4/4] Running Visual-PMI Scissors & matched-object Wilcoxon mechanism-shift analytics..."
python eval/analyze_mechanism_shift.py
