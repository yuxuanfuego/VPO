"""Centralized model and path configuration for Visual-PMI Ordering (VPO).

All defaults use official HuggingFace Hub IDs and repo-relative paths.
Override any checkpoint or dataset location via environment variables or CLI flags.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Model checkpoints (override with local directories if running offline)
LLADA_V_MODEL = os.environ.get("VPO_LLADA_V_MODEL", "GSAI-ML/LLaDA-V")
DREAM_VL_MODEL = os.environ.get("VPO_DREAM_VL_MODEL", "Dream-org/Dream-VL-7B")
MMADA_MODEL = os.environ.get("VPO_MMADA_MODEL", "Gen-Verse/MMaDA-8B-MixCoT")
MAGVIT_MODEL = os.environ.get("VPO_MAGVIT_MODEL", "showlab/magvitv2")
MISTRAL_PPL_MODEL = os.environ.get("VPO_MISTRAL_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
QWEN25_JUDGE_MODEL = os.environ.get("VPO_QWEN25_JUDGE_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
QWEN3_JUDGE_MODEL = os.environ.get("VPO_QWEN3_JUDGE_MODEL", "Qwen/Qwen3-VL-4B-Instruct")

# Data, manifests, and output roots
DATA_DIR = Path(os.environ.get("VPO_DATA_DIR", str(REPO_ROOT / "data")))
OUTPUT_DIR = Path(os.environ.get("VPO_OUTPUT_DIR", str(REPO_ROOT / "outputs")))

COCO_PARQUET = os.environ.get("VPO_COCO_PARQUET", str(DATA_DIR / "coco" / "val-00000-of-00013.parquet"))
COCO_GT_SEG = os.environ.get("VPO_COCO_GT_SEG", str(DATA_DIR / "coco_gt_seg.json"))
MANIFEST_200 = os.environ.get("VPO_MANIFEST_200", str(REPO_ROOT / "data" / "chair_200_manifest.json"))
MANIFEST_500 = os.environ.get("VPO_MANIFEST_500", str(REPO_ROOT / "data" / "chair_500_manifest.json"))
SYNONYMS_PATH = os.environ.get("VPO_SYNONYMS", str(REPO_ROOT / "data" / "synonyms.txt"))

BENCH_DIR = os.environ.get("VPO_BENCH_DIR", str(DATA_DIR / "benchmarks"))
AMBER_DIR = os.environ.get("VPO_AMBER_DIR", str(Path(BENCH_DIR) / "AMBER"))
AMBER_GEN_PARQUET = os.environ.get(
    "VPO_AMBER_GEN_PARQUET", str(Path(AMBER_DIR) / "generative-00000-of-00001.parquet")
)
NLTK_DIR = os.environ.get("VPO_NLTK_DIR", str(DATA_DIR / "nltk_data"))
TMP_DIR = os.environ.get("VPO_TMP_DIR", str(OUTPUT_DIR / "tmp"))

# Optional third-party repos (required only for MMaDA or StepRefine baselines)
MMADA_REPO = os.environ.get("VPO_MMADA_REPO", str(REPO_ROOT / "third_party" / "MMaDA"))
STEPREFINE_REPO = os.environ.get("VPO_STEPREFINE_REPO", str(REPO_ROOT / "third_party" / "mdlm-steprefine"))
