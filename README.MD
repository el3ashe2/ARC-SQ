# 🌐 ARC-SQ: Analytical 3D Spherical Vector Quantization

**Calibration-Free, Codebook-Free Compression & Fused Triton Inference Engine for Dense LLMs, MoE, and Diffusion Models.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![CUDA / Triton](https://img.shields.io/badge/CUDA-Triton-orange.svg)]()

## 🚀 Overview
**ARC-SQ** replaces traditional 1D scalar quantization (NF4, INT4/5) and calibration-heavy methods (GPTQ, AWQ) with **closed-form 3D spherical geometry**. Every 3 channel-aligned weights are grouped into a 3D vector $(x, y, z)$ and encoded directly onto a sphere using:
- **5-bit Geodesic Arc Thread** ($\cos\phi \in [-1, 1]$, encoding elevation and hemisphere without a pole bit)
- **5-bit Azimuth Angle** ($\theta \in [-\pi, \pi]$)
- **6-bit Block Radius** ($R$, scaled per 32-vector block)

Packed into a pure **16-bit (`uint16`)** aligned format ($\approx 5.33\text{ bits/weight}$), ARC-SQ achieves **98.1% Shannon coding efficiency** ($H \approx 15.7\text{ bits}$ out of $16$) with **zero calibration data** and **zero training**.

---

## 📊 Verified Benchmarks (NVIDIA RTX 2070 8GB)

### 1. Cross-Architecture Results (`ARC v4`)

| Model | Type | Original (BF16) | ARC v4 Size | Weight Err% | Quality / Speed |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3.5-0.8B** | Dense LLM | ~1.75 GiB | **841.6 MiB** | **5.78%** | PPL `26.00` • **89.9 tok/s** |
| **Qwen3.5-9B** | Dense LLM | ~18.80 GiB | **6.51 GiB** | **5.74%** | PPL `12.39` • **29.9–33.3 tok/s** (6.9 GB VRAM) |
| **Qwen1.5-MoE-A2.7B** | MoE (14.3B) | ~24.50 GiB | **9.26 GiB** | **5.69%** | PPL `13.61` • **2.22 GiB VRAM** (Direct Top-K) |
| **SDXL-Turbo** | Diffusion UNet | ~6.90 GiB | **4.30 GiB VRAM** | **5.67%** | PSNR `22.75 dB` • SSIM `0.872` |

### 2. Zero-Shot Reasoning vs. GGUF `Q5_K_M`

| Benchmark | Qwen3.5-0.8B (ARC) | Qwen3.5-0.8B (Q5_K_M) | Qwen3.5-9B (ARC) | Qwen3.5-9B (Q5_K_M) |
| :--- | :---: | :---: | :---: | :---: |
| **AI2 ARC-Combined** | **48.22%** | 47.76% | 66.63% | **66.97%** |
| **ARC-Easy** | **57.19%** | 55.96% | — | — |
| **MMLU (Validation)** | **31.52%** | 31.20% | — | — |

---

## ⚡ Quick Start

### 1. Pack any Hugging Face Model to `.arc`
```bash
python arc_format.py pack --model Qwen/Qwen3.5-9B --out qwen3.5-9b-v4.arc --r-bits 6
```

### 2. Launch OpenAI-Compatible Streaming Server (for Open WebUI / VS Code)
```bash
python arc_server.py --arc qwen3.5-9b-v4.arc --host 0.0.0.0 --port 8092
```
Connect **Open WebUI** or **Continue (VS Code)** to `http://localhost:8092/v1`.

### Requirements
```bash
pip install torch transformers triton numpy
# optional: fastapi uvicorn (arc_server.py), lm_eval (arc_eval.py), psutil (arc_moe.py), diffusers/Pillow (arc_diffusion.py)
```
`arc_format.py pack` also supports `--compress-lm-head` and `--quant-embed` (used for the 9B / 0.8B numbers above), and MoE models are packed automatically with `--r-bits 6`.

---

## 📁 Repository Layout

| Path | Description |
| :--- | :--- |
| `arc_format.py` | `.arc` format: pack / load / streaming, ARC v4 (`--r-bits 6`) and v3 (`--codes16`), Q8 embedding, lm_head compression |
| `arc_lib.py` | Shared constants, codebook tables and high-level helpers |
| `arc_fast.py` | Numba CPU kernel (reference / CPU decode) |
| `arc_fast_gpu.py`, `arc_fused_gpu.py` | Legacy Numba-CUDA kernels kept as fallback (imported by `arc_format.py`) |
| `arc_triton_gpu.py` | Fused Triton kernels: split-K vector GEMV, element GEMV, tile unpack |
| `arc_torch_gpu.py` | Pure PyTorch GPU backend (`TorchArcLinear`, `ChunkedArcLinear`, `Q8Embedding`) |
| `arc_fastgen.py` | Decode engine with CUDA Graph + `StaticCache` (greedy / streaming) |
| `arc_server.py` | OpenAI-compatible streaming API server (`/v1`) |
| `arc_moe.py` | MoE support: expert tensors packed as 3D ARC tensors, Direct Top-K, Zstd streams |
| `arc_diffusion.py` | Diffusion UNet compression (`SDXL-Turbo`, 743 layers) |
| `entropy_measure.py` | Shannon entropy measurement of ARC code streams |
| `test_qwen35_server.py`, `arc_eval.py` | Evaluation scripts: PPL, Weight Err%, zero-shot benchmarks (lm-eval) |
| `ARC_Qwen3.5_results.md` | Full experiment log and measured results (Arabic) |
| `benchmarks/` | Final JSON reports for v4 (0.8B, 9B, MoE, vision, entropy) |
| `assets/` | Visual comparison images (`orig_img.png`, `arc_v4_img.png`) |

---

## 🖼️ Vision Compression (`SDXL-Turbo` UNet — 743 Layers)

| Original (`FP16`) | ARC-SQ v4 (`5+5+6` bit, 4.3 GB VRAM) |
| :---: | :---: |
| ![Original](assets/orig_img.png) | ![ARC v4](assets/arc_v4_img.png) |


Ahmed Aamer
