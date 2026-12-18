#!/usr/bin/env bash
# Reproduce LLaDA-V-8B CHAIR-500 main results (Table 1) and evaluate with canonical CHAIR.
# Override model/data paths via environment variables if using local mirrors:
#   export VPO_LLADA_V_MODEL=/path/to/LLaDA-V
#   export VPO_DATA_DIR=/path/to/data
#   export VPO_OUTPUT_DIR=./outputs
set -euo pipefail

export VPO_OUTPUT_DIR="${VPO_OUTPUT_DIR:-./outputs}"
export VPO_MANIFEST_500="${VPO_MANIFEST_500:-./data/chair_500_manifest.json}"

echo "[1/3] Running Base, WHAT, and VPO (gamma=0.25, 0.35) on CHAIR-500..."
python experiments/run_lladav_chair.py \
    --configs b128_base b128_what_0.5 b128_when_0.25 b128_when_0.35 \
    --manifest "${VPO_MANIFEST_500}" --manifest_size 500 --n_images 500

echo "[2/3] Running AAR, VRCD, VRCD+VPO, VISAGE, VIG-Sampler, StepRefine, and VIGOR..."
python experiments/run_lladav_baselines.py \
    --configs b128_aar b128_vrcd b128_vrcd_when_0.25 \
    --manifest "${VPO_MANIFEST_500}" --n_images 500
python experiments/run_lladav_baselines_2026.py \
    --configs b128_visage b128_vig_sampler b128_steprefine b128_vigor \
    --manifest "${VPO_MANIFEST_500}" --n_images 500

echo "[3/3] Evaluating CHAIR-500 metrics and paired bootstrap significance..."
python eval/eval_chair.py \
    "${VPO_OUTPUT_DIR}/results/b128_base.jsonl" \
    "${VPO_OUTPUT_DIR}/results/b128_when_0.25.jsonl" \
    "${VPO_OUTPUT_DIR}/results/b128_when_0.35.jsonl" \
    "${VPO_OUTPUT_DIR}/results_baselines/b128_vrcd_when_0.25.jsonl" \
    --manifest "${VPO_MANIFEST_500}" \
    --out_json "${VPO_OUTPUT_DIR}/chair500_summary.json"
