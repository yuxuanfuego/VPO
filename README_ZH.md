<div align="center">

# 🎯 Visual-PMI Ordering (VPO)

### *扩散多模态大语言模型中的置信度陷阱：揭开顺序如何塑造视觉幻觉*
*The Confidence Trap in Diffusion MLLMs: How Unmasking Order Shapes Visual Hallucination*

<p>
  <a href="./README.md"><b>🇬🇧 English</b></a> &nbsp;|&nbsp;
  <a href="./README_ZH.md"><b>🇨🇳 简体中文</b></a>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.44766"><img src="https://img.shields.io/badge/arXiv-2612.44766-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="./assets/VPO_2612.44766.pdf"><img src="https://img.shields.io/badge/论文-PDF-DC2626?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/任务-免训练%20dMLLM%20解码-2563EB?style=flat-square" alt="Task">
  <img src="https://img.shields.io/badge/Token%20翻转率-0%25%20零篡改-16A34A?style=flat-square" alt="Zero Flips">
  <img src="https://img.shields.io/badge/空分支开销-仅%206.1%25%20FLOPs-7C3AED?style=flat-square" alt="FLOPs">
  <img src="https://img.shields.io/badge/支持架构-LLaDA--V%20%7C%20Dream--VL%20%7C%20MMaDA-EA580C?style=flat-square" alt="Models">
  <img src="https://img.shields.io/badge/开源协议-MIT-4B5563?style=flat-square" alt="License">
</p>

</div>

---

<p align="center">
  <img src="./assets/fig1_teaser.png?v=2" width="600" alt="VPO 动机示意图：真实 MSCOCO 滨水场景中 Confidence Order (Base) 与 Visual-PMI Order (VPO) 对比">
</p>

> 💡 **一句话总结（TL;DR）**：扩散多模态大模型（`LLaDA-V`、`Dream-VL`、`MMaDA`）默认使用的**置信度优先揭开（Confidence Ordering）**存在系统性的 **置信度陷阱（Confidence Trap）**——模型会抢先把高概率的语法空话与套话模板（如 *"the"*、*"image"*、*"a"*、*"captures"*、*"well-organized"*）锁死在画布上，导致后段被掩码的物体槽位沦为语言先验补全，引发高达 **15×–23×** 的视觉幻觉激增。
> **Visual-PMI Ordering (VPO)** 完全不篡改任何位置的局部 argmax 预测（**0% Token 翻转**），仅通过极轻量的 **去图（drop-image）空分支**（仅增加 `6.1%` 未缓存 FLOPs）计算词级视觉互信息（Visual-PMI），将视觉实体的揭开顺序提前——先锚定真实物体、再填充连接语法，并可与 `VRCD` 正交叠加，在准确率、流畅度（PPL）与双开源 VLM-as-a-Judge 盲评中全面领先。

---

## ✨ 核心亮点

- 🔍 **普适规律：置信度陷阱 & Visual-PMI 剪刀差定律**：横跨三种完全不同的视觉表征架构——连续 SigLIP2（`LLaDA-V-8B`）、移位 Logit Qwen2-ViT（`Dream-VL-7B`）与离散 MAGVIT-v2 VQ（`MMaDA-8B-MixCoT`），随着去噪进度 $\rho \in [0,1]$ 推进，幻觉率飙升 **15×–23×**，而 Visual-PMI $\bar{\Delta}$ 单调衰减。仅靠“揭开步数 $\rho$”检测幻觉即可达到 **0.740–0.836 AUROC**，超越局部熵与置信度 **+0.128 至 +0.239**。
- 🧪 **严格因果验证（0% 词表翻转）**：仅调整揭开顺序即可在 `LLaDA-V-8B` 上构建严格单调的四级因果阶梯：**`Anti` (62.52 F1) < `Random` (67.49) < `Base` (70.51) < `VPO` (72.57)**，确证“何时揭开（When）”对视觉接地具有因果支配力。
- ⚡ **极简高效（零翻转、仅 6.1% FLOPs）**：VPO 保持局部预测 $x_{0,i}^{(t)}$ 纹丝不动（`0% flips`），仅在揭开优先级中引入加权 Visual-PMI：$\ell_i^{(t)} = \log p_\theta(x_{0,i}^{(t)} \mid V,q,y^{(t)}) + \gamma\,\Delta_i^{(t)}$；去图空分支彻底移除视觉 token（序列长度从 `~3,821` 压缩至 `~188`，比掩码图像分支 `VIGOR` 短 **16×**）。
- 🧩 **正交叠加（`VRCD + VPO`）**：VPO 抑制**纵向（跨步）**语言先验漂移，`VRCD` 抑制**横向（同一步内）**空间重复；二者在对数空间直接相加，斩获 **3 基准均值 F1 #1（66.23）**、**Mistral-7B 困惑度 #1（6.27 / 6.01）** 以及 **`Qwen2.5-VL-3B` 与 `Qwen3-VL-4B` 双盲评 #1**。
- 🧭 **清晰的能力边界**：通过系统的负对照实验，明确刻画了 VPO 的有效区间（KV 缓存/高幻觉下的开放式描述生成，以及多物体关系验证 **`AMBER-Relation` +6.7%**，$p{=}1.1{\times}10^{-23}$）与中性边界（无缓存精确 `LLaDA-V` CHAIR-500、离散 VQ 编码器感知错认及单物体短问 VQA）。

---

## 🧠 方法框架

<p align="center">
  <img src="./assets/fig3_framework.png?v=2" width="96%" alt="VPO 框架总览：非对称双分支前向与解耦 What/When 及 VRCD 重排序">
</p>

在每个去噪步 $t$，VPO 严格解耦 **预测什么词（WHAT）** 与 **何时揭开（WHEN）**：

$$\begin{aligned}
x_{0,i}^{(t)} &= \arg\max_{w \in \mathcal{V}} \log p_\theta(w \mid V, q, y^{(t)}) \qquad\qquad\qquad\quad\ \text{（0\% 词翻转，完全无损）} \\
\Delta_i^{(t)} &= \log p_\theta(x_{0,i}^{(t)} \mid V, q, y^{(t)}) - \log p_\theta(x_{0,i}^{(t)} \mid q, y^{(t)}) \quad\ \text{（去图分支词级 Visual-PMI）} \\
\ell_i^{(t)} &= \log p_\theta(x_{0,i}^{(t)} \mid V, q, y^{(t)}) + \gamma\,\Delta_i^{(t)} \qquad\qquad\quad\ \text{（VPO 揭开优先级，}\gamma \in [0.25, 0.35]\text{）}
\end{aligned}$$

### 💻 核心代码（约 10 行 PyTorch 即插即用）

```python
# 共享冻结权重：有图主分支 + 极轻量去图（drop-image）空分支
logp_vis  = F.log_softmax(model(inputs_embeds=full_embeds).logits[:, prompt_len:], dim=-1)
logp_null = F.log_softmax(model(inputs_embeds=null_embeds).logits[:, null_len:],   dim=-1)

# 1. WHAT：保持局部贪婪预测完全不变（0% Token 翻转）
conf_vis, x0 = logp_vis.max(dim=-1)

# 2. WHEN：计算词级 Visual-PMI 与 VPO 优先级分数
logp_null_x0 = logp_null.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
vpmi = conf_vis - logp_null_x0
score = conf_vis + gamma * vpmi  # 推荐 gamma ∈ [0.25, 0.35]

# 3. 可选：正交叠加横向去重惩罚（VRCD + VPO）
# score[top_W] -= alpha * torch.log1p(vrcd_redundancy[top_W])
```

<details>
<summary>📊 <b>点击展开：三架构 Visual-PMI 剪刀差定律 & 精度-召回帕累托前沿</b></summary>
<br>
<p align="center">
  <img src="./assets/fig2_scissors.png" width="92%" alt="三架构 Visual-PMI 剪刀差定律与 AUROC 对比">
</p>
<p align="center">
  <img src="./assets/fig5_pareto.png" width="92%" alt="精度-召回帕累托前沿">
</p>
</details>

---

## 🏆 核心实验结果

### 1️⃣ `LLaDA-V-8B` 双基准主对比：MSCOCO `CHAIR-500` ($N{=}500$) & `AMBER-Gen` ($N{=}1{,}004$)

| 方法 (`LLaDA-V-8B`, Fast-dLLM) | CS ↓ | CI ↓ | Rec ↑ | **CHAIR F1 ↑** | Rep% ↓ | PPL ↓ | AMBER Cov ↑ | **AMBER F1 ↑** | **双基准均值 F1 ↑** | 速度 s/im (C/A) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (Confidence) | 26.80 | 13.75 | 58.52 | 69.73 | 1.20 | 6.94 | 35.2 | 51.53 | 60.63 | 3.5 / 1.2 |
| `WHAT` ($\gamma{=}0.5$, 类 VCD) | 26.00 | 12.82 | 58.69 | 70.15 | 1.22 | 7.17 | 37.6 | 54.02 | 62.09 | 4.7 / 2.0 |
| `AAR` (2026) | 26.20 | 13.09 | 57.71 | 69.36 | 0.86 | 7.67 | 35.1 | 51.41 | 60.39 | 2.7 / 1.3 |
| `VISAGE` (2026) | 26.00 | 13.65 | 58.29 | 69.60 | 1.20 | 6.87 | 34.5 | 50.69 | 60.15 | 2.7 / 1.2 |
| `VIG-Sampler` (2026) | 23.80 | 12.73 | 56.78 | 68.80 | **0.09** | 5.05† | 36.2 | 52.53 | 60.67 | 2.7 / 1.3 |
| `StepRefine` (2026) | 23.40 | 12.96 | 56.03 | 68.17 | 1.49 | 6.91 | 34.5 | 50.74 | 59.46 | 3.1 / 1.4 |
| `VRCD` (2026) | 26.80 | 13.52 | **60.78** | 71.39 | 0.28 | 5.98 | 35.0 | 51.31 | 61.35 | 2.7 / 1.3 |
| `VIGOR` (2026, 全掩码分支) | **21.60** | **11.35** | 58.40 | 70.41 | 2.11 | 9.13 | **38.6** | **54.99** | 62.70 | 5.4 / 2.5 |
| **`VPO` ($\gamma{=}0.25$, Ours)** | 24.00 | 12.05 | 57.94 | 69.86 | 1.21 | 7.37 | 37.1 | 53.46 | 61.66 | 4.7 / 2.0 |
| **`VPO` ($\gamma{=}0.35$, Ours)** | 24.00 | 12.07 | 60.37 | **71.59*** | 1.22 | 7.35 | 37.5 | 53.85 | **62.72** | 4.7 / 2.0 |
| **`VRCD + VPO` ($\gamma{=}0.25$, Ours)** | 25.40 | 12.33 | 60.14 | 71.34* | 0.36 | **6.27** | 37.6 | 53.93 | 62.64 | 4.7 / 2.0 |
| *`Base` (无缓存精确前向，慢 5–6×)* | *25.60* | *12.42* | *60.08* | *71.27* | *1.04* | *7.04* | *35.6* | *51.88* | *61.58* | *23.9 / 11.8* |

<sub>* 配对自助法（paired bootstrap）相对 `Base` 显著提升（$p < 0.05$）。† `VIG-Sampler` 低 PPL 源自严重的 Dist-2 多样性坍塌（73.2%）。</sub>

### 2️⃣ 跨架构泛化（`Dream-VL-7B` 无缓存精确前向）与 `AMBER-Disc`（14,216 题）

| 评测维度 | `Base` | `VIGOR` | `VRCD` | **`VPO` (Ours)** | **`VRCD + VPO` (Ours)** |
|:---|---:|---:|---:|---:|---:|
| **`Dream-VL-7B` CHAIR-200 F1 ↑** | 68.79 | 71.71 | 73.12 | 71.68* (0.83% 重复率) | **73.42*** (0.45% 重复率) |
| **`Dream-VL-7B` AMBER-Gen F1 ↑** ($N{=}1{,}004$) | 56.49 | 58.29 (1.41% 重复率) | 57.68 | **57.77*** (0.68% 重复率) | **58.09*** (**4.2 CH, 0.37% 重复率**) |
| **三基准均值 F1 ↑** (LLaDA CHAIR+AMBER + Dream CHAIR) | 63.35 | 65.70 | 65.27 | 65.71 | **66.23 (第一)** |
| **`AMBER-Disc` 空间关系准确率 ↑** ($N{=}14{,}216$) | 61.1% | — | — | **67.8% (+6.7%, $p{=}1.1{\times}10^{-23}$)** | **66.8% (+5.7%)** |

---

## 🚀 快速开始

### 1. 环境安装

```bash
git clone https://github.com/yuxuanfuego/VPO.git
cd VPO

conda create -n vpo python=3.10 -y
conda activate vpo

pip install -r requirements.txt
python -m spacy download en_core_web_lg
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('wordnet')"
```

> 📌 **模型依赖说明**：运行 `LLaDA-V-8B` 请先按官方仓库 [GSAI-ML/LLaDA-V](https://github.com/GSAI-ML/LLaDA-V) 安装 `llava` 包；如需复现 `MMaDA-8B-MixCoT` 或 `StepRefine` 基线，请将对应上游代码克隆至 `third_party/`（或通过环境变量 `VPO_MMADA_REPO` / `VPO_STEPREFINE_REPO` 指定路径）。

### 2. 单图快速体验（`Base` vs. `VPO` 对比）

```bash
python demo.py \
    --image path/to/your_image.jpg \
    --model GSAI-ML/LLaDA-V \
    --gamma 0.35
```

### 3. 路径配置（零硬编码本地路径）

所有模型与数据路径均由 `vpo/config.py` 统一管理，默认使用 HuggingFace 官方模型 ID 与仓库相对路径；如使用本地权重或自定义数据目录，仅需设置环境变量：

```bash
export VPO_LLADA_V_MODEL="GSAI-ML/LLaDA-V"          # 或本地 LLaDA-V 权重路径
export VPO_DREAM_VL_MODEL="Dream-org/Dream-VL-7B"   # 或本地 Dream-VL-7B 权重路径
export VPO_MMADA_MODEL="Gen-Verse/MMaDA-8B-MixCoT"  # 或本地 MMaDA-8B 权重路径
export VPO_MAGVIT_MODEL="showlab/magvitv2"          # 或本地 MAGVIT-v2 路径
export VPO_DATA_DIR="./data"                        # MSCOCO、AMBER 与 VQA 数据根目录
export VPO_OUTPUT_DIR="./outputs"                   # 生成结果与评测汇总输出目录
```

---

## 🔬 论文实验一键复现

| 实验模块 | 运行命令 |
|:---|:---|
| 🖼️ **LLaDA-V CHAIR-500 主实验**（Table 1 & Pareto） | `bash scripts/run_chair_lladav.sh` |
| 📊 **LLaDA-V AMBER-Gen & AMBER-Disc**（Table 1 & 3） | `bash scripts/run_amber_lladav.sh` |
| 🌐 **跨架构 Dream-VL & MMaDA**（Table 2 & 附录） | `bash scripts/run_cross_arch.sh` |
| ❓ **短问 VQA 负对照**（`HallusionBench`、`POPE-adv`、`MMStar`） | `python experiments/run_lladav_vqa.py --bench hallusion --n_samples 951` |
| 🧪 **消融、流畅度 PPL 与双 VLM 盲评**（Sec. 6.3 & 附录） | `bash scripts/run_eval_and_ablations.sh` |

> ✅ 仓库 `data/` 目录已内置论文严格复现所需的固定随机种子样本清单（`chair_200_manifest.json`、`chair_500_manifest.json`，seed `42`）与标准同义词表 `synonyms.txt`。

---

## 📁 仓库目录结构

```text
VPO/
├── README.md                           # 🇬🇧 英文主页说明
├── README_ZH.md                        # 🇨🇳 中文主页说明
├── demo.py                             # ⚡ 单图 Base vs. VPO 对比演示脚本
├── vpo/
│   ├── config.py                       # ⚙️ 统一环境变量与 HuggingFace 路径管理
│   └── sampler.py                      # 🎯 Visual-PMI Ordering (VPO) 核心采样器（0% 翻转）
├── experiments/
│   ├── run_lladav_chair.py             # LLaDA-V CHAIR-200 / CHAIR-500（Base/VPO/What/Anti/Exact）
│   ├── run_lladav_baselines.py         # LLaDA-V 上的 AAR、VRCD、VRCD+VPO
│   ├── run_lladav_baselines_2026.py    # LLaDA-V 上的 VISAGE、VIG-Sampler、StepRefine、VIGOR
│   ├── run_lladav_amber.py             # LLaDA-V AMBER-Generative（Fast-dLLM）
│   ├── run_lladav_amber_exact.py       # LLaDA-V AMBER-Generative（无缓存精确前向）
│   ├── run_lladav_amber_disc.py        # LLaDA-V AMBER-Discriminative（14,216 题）
│   ├── run_lladav_vqa.py               # HallusionBench、POPE-adv、MMStar
│   ├── run_lladav_ablations.py         # 四级因果阶梯（Random）与 2×2 正交消融
│   ├── run_lladav_step_stride.py       # 去噪步数敏感性（S=32/64/128）与 Stride-2 消融
│   ├── run_dreamvl_chair.py            # Dream-VL-7B CHAIR-200（Base/VPO/Anti/What）
│   ├── run_dreamvl_baselines.py        # Dream-VL-7B 全套 2026 基线与 VRCD+VPO
│   ├── run_dreamvl_amber.py            # Dream-VL-7B 全量 AMBER-Generative（N=1,004）
│   └── run_mmada_chair.py              # MMaDA-8B-MixCoT CHAIR-200（B=128 & B=32）
├── eval/
│   ├── eval_chair.py                   # 标准 CHAIR、Recall、F1、Rep%、Dist-2 与剪刀差 AUROC
│   ├── eval_suite.py                   # 配对自助法显著性检验汇总
│   ├── eval_amber_bootstrap.py         # AMBER-Gen 逐图配对显著性评测
│   ├── eval_fluency_and_judge.py       # Mistral-7B 困惑度 + Qwen2.5-VL-3B 盲评
│   ├── eval_qwen3vl_judge.py           # Qwen3-VL-4B 第二裁判盲评与相关性检验
│   ├── analyze_scissors.py             # Visual-PMI 剪刀差诊断分析
│   └── analyze_mechanism_shift.py      # 同图同物体配对 Wilcoxon 提前揭开机理检验
├── scripts/                            # 🐚 一键复现 Shell 脚本
├── data/                               # 📋 固定种子 CHAIR-200/500 清单与同义词表
└── assets/                             # 🖼️ 论文 PDF（VPO_2612.44766.pdf）与高清动机图、框架图、剪刀差及帕累托图
```

---

## 📝 引用（Citation）

如果您发现 VPO 对您的研究有所帮助，欢迎引用我们的论文：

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

## 🙏 致谢与开源协议

- 本项目基于开源扩散多模态模型与评测框架构建：[LLaDA-V](https://github.com/GSAI-ML/LLaDA-V)、[Dream-VL](https://github.com/DreamLM/Dream-VL)、[MMaDA](https://github.com/Gen-Verse/MMaDA)、[VRCD](https://github.com/Yuan-S/VRCD)、[CHAIR](https://github.com/LisaAnne/Hallucination) 与 [AMBER](https://github.com/junyangwang0410/AMBER)。
- 代码采用 [MIT License](./LICENSE) 开源协议。
