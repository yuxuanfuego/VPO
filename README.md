<div align="center">

# 🎯 Visual-PMI Ordering (VPO)

### *The Confidence Trap in Diffusion MLLMs: How Unmasking Order Shapes Visual Hallucination*

<p>
  <a href="./README.md"><b>🇬🇧 English</b></a> &nbsp;|&nbsp;
  <a href="./README_ZH.md"><b>🇨🇳 简体中文</b></a>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.44766"><img src="https://img.shields.io/badge/arXiv-2612.44766-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="./assets/VPO_2612.44766.pdf"><img src="https://img.shields.io/badge/Paper-PDF-DC2626?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/Task-Training--Free%20dMLLM%20Decoding-2563EB?style=flat-square" alt="Task">
  <img src="https://img.shields.io/badge/Token%20Flips-0%25%20Untouched-16A34A?style=flat-square" alt="Zero Flips">
  <img src="https://img.shields.io/badge/Null%20Pass%20Overhead-6.1%25%20FLOPs-7C3AED?style=flat-square" alt="FLOPs">
  <img src="https://img.shields.io/badge/Models-LLaDA--V%20%7C%20Dream--VL%20%7C%20MMaDA-EA580C?style=flat-square" alt="Models">
  <img src="https://img.shields.io/badge/License-MIT-4B5563?style=flat-square" alt="License">
</p>

</div>

---

<p align="center">
  <img src="./assets/fig1_teaser.png?v=2" width="600" alt="VPO Teaser: Confidence Order (Base) vs. Visual-PMI Order (VPO) on real MSCOCO waterfront scene">
</p>

> 💡 **TL;DR**: Standard confidence-ordered unmasking in Diffusion MLLMs (`LLaDA-V`, `Dream-VL`, `MMaDA`) falls into a **Confidence Trap** — locking high-probability syntactic boilerplate (*"the"*, *"image"*, *"a"*, *"captures"*, *"well-organized"*) first while deferring visual objects until language priors dominate (15×–23× late hallucination surge).
> **Visual-PMI Ordering (VPO)** leaves every local argmax prediction **100% untouched (0% token flips)** and adjusts *only* unmasking priority via a lightweight **drop-image** contrast (`6.1%` uncached FLOPs) — anchoring visual facts first and composing orthogonally with `VRCD` to lead accuracy, perplexity, and dual blind VLM-as-a-Judge evaluations.

---

## ✨ Highlights

- 🔍 **The Confidence Trap & Visual-PMI Scissors Law**: Across three heterogeneous dMLLMs — continuous SigLIP2 (`LLaDA-V-8B`), shifted-logit Qwen2-ViT (`Dream-VL-7B`), and discrete MAGVIT-v2 VQ (`MMaDA-8B-MixCoT`) — hallucination rate surges **15×–23×** over unmasking progress $\rho \in [0,1]$ while Visual-PMI $\bar{\Delta}$ decays monotonically. Unmasking step $\rho$ alone reaches **0.740–0.836 AUROC**, beating local entropy and confidence by **+0.128 to +0.239**.
- 🧪 **Causal Verification (0% Flips)**: Pure unmasking-order manipulation forms a strict four-level causal ladder on `LLaDA-V-8B`: **`Anti` (62.52 F1) < `Random` (67.49) < `Base` (70.51) < `VPO` (72.57)**, confirming unmasking order causally governs visual grounding.
- ⚡ **Ultra-Simple & Fast (Zero Token Flips, 6.1% FLOPs)**: VPO keeps local argmax predictions identical (`0% flips`) and scores masked slots by $\ell_i^{(t)} = \log p_\theta(x_{0,i}^{(t)} \mid V,q,y^{(t)}) + \gamma\,\Delta_i^{(t)}$, using a **drop-image** null branch (`~188` vs. `~3,821` tokens — **16× shorter** than mask-image `VIGOR`).
- 🧩 **Orthogonal Composition (`VRCD + VPO`)**: VPO suppresses *vertical* (cross-step) language-prior drift while `VRCD` suppresses *horizontal* (same-step) spatial repetition — combining cleanly in log-space to rank **#1 on 3-benchmark mean F1 (66.23)**, **#1 on Mistral-7B PPL (6.27 / 6.01)**, and **#1 on both `Qwen2.5-VL-3B` and `Qwen3-VL-4B` blind judges**.
- 🧭 **Honest Regime Boundaries**: We explicitly map where unmasking order governs grounding (open-ended captioning under caching or high hallucination, multi-object relational verification **+6.7% on AMBER-Relation**, $p{=}1.1{\times}10^{-23}$) and where it stays neutral (exact uncached `LLaDA-V` on CHAIR-500, discrete-VQ perceptual errors on `MMaDA`, single-object VQA).

---

## 🧠 Method Overview

<p align="center">
  <img src="./assets/fig3_framework.png?v=2" width="96%" alt="VPO Framework Overview: Asymmetric Dual-branch Pass and Decoupled What vs. When & VRCD Re-ranking">
</p>

At each denoising step $t$, VPO strictly decouples **WHAT** is predicted from **WHEN** it is unmasked:

$$\begin{aligned}
x_{0,i}^{(t)} &= \arg\max_{w \in \mathcal{V}} \log p_\theta(w \mid V, q, y^{(t)}) \qquad\qquad\qquad\quad\ \text{(0\% token flips)} \\
\Delta_i^{(t)} &= \log p_\theta(x_{0,i}^{(t)} \mid V, q, y^{(t)}) - \log p_\theta(x_{0,i}^{(t)} \mid q, y^{(t)}) \quad\ \text{(drop-image Visual-PMI)} \\
\ell_i^{(t)} &= \log p_\theta(x_{0,i}^{(t)} \mid V, q, y^{(t)}) + \gamma\,\Delta_i^{(t)} \qquad\qquad\quad\ \text{(VPO priority, }\gamma \in [0.25, 0.35]\text{)}
\end{aligned}$$

### 💻 Core Implementation (~10 Lines of PyTorch)

```python
# Multimodal & lightweight drop-image log-probabilities (shared frozen weights)
logp_vis  = F.log_softmax(model(inputs_embeds=full_embeds).logits[:, prompt_len:], dim=-1)
logp_null = F.log_softmax(model(inputs_embeds=null_embeds).logits[:, null_len:],   dim=-1)

# 1. WHAT: Untouched greedy argmax (0% token flips)
conf_vis, x0 = logp_vis.max(dim=-1)

# 2. WHEN: Token-level Visual-PMI + VPO priority score
logp_null_x0 = logp_null.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
vpmi = conf_vis - logp_null_x0
score = conf_vis + gamma * vpmi  # gamma in [0.25, 0.35]

# 3. Optional orthogonal horizontal de-redundancy (VRCD + VPO)
# score[top_W] -= alpha * torch.log1p(vrcd_redundancy[top_W])
```

<details>
<summary>📊 <b>Click to view the Visual-PMI Scissors Law & Precision–Recall Pareto Frontier</b></summary>
<br>
<p align="center">
  <img src="./assets/fig2_scissors.png" width="92%" alt="Visual-PMI Scissors Law across 3 architectures">
</p>
<p align="center">
  <img src="./assets/fig5_pareto.png" width="92%" alt="Precision-Recall Pareto Frontier">
</p>
</details>

---

## 🏆 Main Experimental Results

### 1️⃣ `LLaDA-V-8B` on MSCOCO `CHAIR-500` ($N{=}500$) & `AMBER-Gen` ($N{=}1{,}004$)

| Method (`LLaDA-V-8B`, Fast-dLLM) | CS ↓ | CI ↓ | Rec ↑ | **CHAIR F1 ↑** | Rep% ↓ | PPL ↓ | AMBER Cov ↑ | **AMBER F1 ↑** | **Avg F1 ↑** | s/im (C/A) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (Confidence) | 26.80 | 13.75 | 58.52 | 69.73 | 1.20 | 6.94 | 35.2 | 51.53 | 60.63 | 3.5 / 1.2 |
| `WHAT` ($\gamma{=}0.5$, VCD-style) | 26.00 | 12.82 | 58.69 | 70.15 | 1.22 | 7.17 | 37.6 | 54.02 | 62.09 | 4.7 / 2.0 |
| `AAR` (2026) | 26.20 | 13.09 | 57.71 | 69.36 | 0.86 | 7.67 | 35.1 | 51.41 | 60.39 | 2.7 / 1.3 |
| `VISAGE` (2026) | 26.00 | 13.65 | 58.29 | 69.60 | 1.20 | 6.87 | 34.5 | 50.69 | 60.15 | 2.7 / 1.2 |
| `VIG-Sampler` (2026) | 23.80 | 12.73 | 56.78 | 68.80 | **0.09** | 5.05† | 36.2 | 52.53 | 60.67 | 2.7 / 1.3 |
| `StepRefine` (2026) | 23.40 | 12.96 | 56.03 | 68.17 | 1.49 | 6.91 | 34.5 | 50.74 | 59.46 | 3.1 / 1.4 |
| `VRCD` (2026) | 26.80 | 13.52 | **60.78** | 71.39 | 0.28 | 5.98 | 35.0 | 51.31 | 61.35 | 2.7 / 1.3 |
| `VIGOR` (2026, full-mask) | **21.60** | **11.35** | 58.40 | 70.41 | 2.11 | 9.13 | **38.6** | **54.99** | 62.70 | 5.4 / 2.5 |
| **`VPO` ($\gamma{=}0.25$, Ours)** | 24.00 | 12.05 | 57.94 | 69.86 | 1.21 | 7.37 | 37.1 | 53.46 | 61.66 | 4.7 / 2.0 |
| **`VPO` ($\gamma{=}0.35$, Ours)** | 24.00 | 12.07 | 60.37 | **71.59*** | 1.22 | 7.35 | 37.5 | 53.85 | **62.72** | 4.7 / 2.0 |
| **`VRCD + VPO` ($\gamma{=}0.25$, Ours)** | 25.40 | 12.33 | 60.14 | 71.34* | 0.36 | **6.27** | 37.6 | 53.93 | 62.64 | 4.7 / 2.0 |
| *`Base` (Exact Uncached, 5–6× slower)* | *25.60* | *12.42* | *60.08* | *71.27* | *1.04* | *7.04* | *35.6* | *51.88* | *61.58* | *23.9 / 11.8* |

<sub>* Paired bootstrap CHAIR-500 F1 gain over `Base` ($p < 0.05$). † `VIG-Sampler` low PPL reflects severe Dist-2 diversity collapse (73.2%).</sub>

### 2️⃣ Cross-Architecture `Dream-VL-7B` (Exact Uncached) & `AMBER-Discriminative` (14,216 Qs)

| Setting | `Base` | `VIGOR` | `VRCD` | **`VPO` (Ours)** | **`VRCD + VPO` (Ours)** |
|:---|---:|---:|---:|---:|---:|
| **`Dream-VL-7B` CHAIR-200 F1 ↑** | 68.79 | 71.71 | 73.12 | 71.68* (0.83% Rep) | **73.42*** (0.45% Rep) |
| **`Dream-VL-7B` AMBER-Gen F1 ↑** ($N{=}1{,}004$) | 56.49 | 58.29 (1.41% Rep) | 57.68 | **57.77*** (0.68% Rep) | **58.09*** (**4.2 CH, 0.37% Rep**) |
| **3-Benchmark Mean F1 ↑** (LLaDA CHAIR+AMBER + Dream CHAIR) | 63.35 | 65.70 | 65.27 | 65.71 | **66.23 (#1)** |
| **`AMBER-Disc` Relation Acc ↑** ($N{=}14{,}216$) | 61.1% | — | — | **67.8% (+6.7%, $p{=}1.1{\times}10^{-23}$)** | **66.8% (+5.7%)** |

---

## 🚀 Quick Start

### 1. Environment Installation

```bash
git clone https://github.com/yuxuanfuego/VPO.git
cd VPO

conda create -n vpo python=3.10 -y
conda activate vpo

pip install -r requirements.txt
python -m spacy download en_core_web_lg
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('wordnet')"
```

> 📌 **Backbone Packages**: Install the official `llava` package from [GSAI-ML/LLaDA-V](https://github.com/GSAI-ML/LLaDA-V) for `LLaDA-V-8B` experiments. For `MMaDA-8B-MixCoT` or `StepRefine` comparisons, clone the respective upstream repos into `third_party/` (or set `VPO_MMADA_REPO` / `VPO_STEPREFINE_REPO`).

### 2. Single-Image Demo (`Base` vs. `VPO`)

```bash
python demo.py \
    --image path/to/your_image.jpg \
    --model GSAI-ML/LLaDA-V \
    --gamma 0.35
```

### 3. Configuration via Environment Variables (Zero Hardcoded Paths!)

All checkpoints and dataset paths resolve through `vpo/config.py` using official HuggingFace Hub IDs and repo-relative paths by default. To point to local mirrors or custom directories:

```bash
export VPO_LLADA_V_MODEL="GSAI-ML/LLaDA-V"          # or /path/to/local/LLaDA-V
export VPO_DREAM_VL_MODEL="Dream-org/Dream-VL-7B"   # or /path/to/local/Dream-VL-7B
export VPO_MMADA_MODEL="Gen-Verse/MMaDA-8B-MixCoT"  # or /path/to/local/MMaDA-8B-MixCoT
export VPO_MAGVIT_MODEL="showlab/magvitv2"          # or /path/to/local/magvitv2
export VPO_DATA_DIR="./data"                        # MSCOCO parquet, coco_gt_seg.json, AMBER, VQA benchmarks
export VPO_OUTPUT_DIR="./outputs"                   # Output JSONL traces & evaluation summaries
```

---

## 🔬 Reproducing Paper Experiments

| Experiment | Command |
|:---|:---|
| 🖼️ **LLaDA-V CHAIR-500** (Table 1 & Pareto) | `bash scripts/run_chair_lladav.sh` |
| 📊 **LLaDA-V AMBER-Gen & AMBER-Disc** (Tables 1 & 3) | `bash scripts/run_amber_lladav.sh` |
| 🌐 **Cross-Architecture Dream-VL & MMaDA** (Table 2 & App.) | `bash scripts/run_cross_arch.sh` |
| ❓ **Short-Form VQA** (`HallusionBench`, `POPE-adv`, `MMStar`) | `python experiments/run_lladav_vqa.py --bench hallusion --n_samples 951` |
| 🧪 **Ablations, Fluency PPL & Dual VLM-Judge** (Sec. 6.3 & App.) | `bash scripts/run_eval_and_ablations.sh` |

> ✅ The exact seeded manifests (`data/chair_200_manifest.json`, `data/chair_500_manifest.json`, seed `42`) and canonical MSCOCO `data/synonyms.txt` are included directly in this repository for bit-exact benchmark splits.

---

## 📁 Repository Structure

```text
VPO/
├── README.md                           # 🇬🇧 English documentation
├── README_ZH.md                        # 🇨🇳 Chinese documentation
├── demo.py                             # ⚡ 1-image interactive Base vs. VPO demo
├── vpo/
│   ├── config.py                       # ⚙️ Centralized env-var & HuggingFace path defaults
│   └── sampler.py                      # 🎯 Core Visual-PMI Ordering (VPO) sampler (0% flips)
├── experiments/
│   ├── run_lladav_chair.py             # LLaDA-V CHAIR-200 / CHAIR-500 (Base, VPO, What, Anti, Exact)
│   ├── run_lladav_baselines.py         # AAR, VRCD, VRCD+VPO on LLaDA-V
│   ├── run_lladav_baselines_2026.py    # VISAGE, VIG-Sampler, StepRefine, VIGOR on LLaDA-V
│   ├── run_lladav_amber.py             # LLaDA-V AMBER-Generative (Fast-dLLM)
│   ├── run_lladav_amber_exact.py       # LLaDA-V AMBER-Generative (Exact Uncached)
│   ├── run_lladav_amber_disc.py        # LLaDA-V AMBER-Discriminative (14,216 Qs)
│   ├── run_lladav_vqa.py               # HallusionBench, POPE-adv, MMStar
│   ├── run_lladav_ablations.py         # Causal ladder (Random) & 2x2 VPO vs. VIGOR ablation
│   ├── run_lladav_step_stride.py       # Step sensitivity (S=32/64/128) & Stride-2 ablation
│   ├── run_dreamvl_chair.py            # Dream-VL-7B CHAIR-200 (Base, VPO, Anti, What)
│   ├── run_dreamvl_baselines.py        # All 2026 baselines & VRCD+VPO on Dream-VL-7B
│   ├── run_dreamvl_amber.py            # Dream-VL-7B full AMBER-Generative (N=1,004)
│   └── run_mmada_chair.py              # MMaDA-8B-MixCoT CHAIR-200 (B=128 & B=32)
├── eval/
│   ├── eval_chair.py                   # Canonical CHAIR, Recall, F1, Rep%, Dist-2, Scissors AUROC
│   ├── eval_suite.py                   # Paired bootstrap significance testing
│   ├── eval_amber_bootstrap.py         # AMBER-Gen per-image paired bootstrap evaluator
│   ├── eval_fluency_and_judge.py       # Mistral-7B PPL + Qwen2.5-VL-3B blind judge
│   ├── eval_qwen3vl_judge.py           # Qwen3-VL-4B second blind judge & Spearman agreement
│   ├── analyze_scissors.py             # Visual-PMI Scissors Law diagnostics
│   └── analyze_mechanism_shift.py      # Matched-object Wilcoxon unmasking-shift proof
├── scripts/                            # 🐚 One-click reproduction shell scripts
├── data/                               # 📋 Seeded CHAIR-200/500 manifests & synonyms.txt
└── assets/                             # 🖼️ Paper PDF (VPO_2612.44766.pdf), teaser, framework, scissors & Pareto figures
```

---

## 📝 Citation

If you find VPO useful for your research, please cite our paper:

```bibtex
@article{fu2026vpo,
  title   = {The Confidence Trap in Diffusion MLLMs: How Unmasking Order Shapes Visual Hallucination},
  author  = {Fu, Yuxuan and Wang, Ruiqing and Tan, Xiaoyu and Hao, Teqi and Shi, Shaojie and Qiu, Xihe},
  journal = {arXiv preprint arXiv:2612.44766},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.44766}
}
```

---

## 🙏 Acknowledgements & License

- Built upon open-source Diffusion MLLMs and evaluation suites: [LLaDA-V](https://github.com/GSAI-ML/LLaDA-V), [Dream-VL](https://github.com/DreamLM/Dream-VL), [MMaDA](https://github.com/Gen-Verse/MMaDA), [VRCD](https://github.com/Yuan-S/VRCD), [CHAIR](https://github.com/LisaAnne/Hallucination), and [AMBER](https://github.com/junyangwang0410/AMBER).
- Released under the [MIT License](./LICENSE).
