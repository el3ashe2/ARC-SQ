# 🌐 ARC-SQ: Analytical 3D Spherical Vector Quantization

**Calibration-Free, Codebook-Free Compression & Fused Triton Inference Engine for Dense LLMs, MoE, and Diffusion Models.**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35357518-2e8b57.svg)](https://doi.org/10.6084/m9.figshare.35357518)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![PyPI](https://img.shields.io/pypi/v/arc-sq.svg)](https://pypi.org/project/arc-sq/)
[![CUDA / Triton](https://img.shields.io/badge/CUDA-Triton-orange.svg)]()
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/el3ashe2/ARC-SQ/blob/main/notebooks/ARC_SQ_Colab.ipynb)

**📄 Paper:** *ARC-SQ: Calibration-Free 3D Analytical Spherical Vector Quantization for Dense, MoE, and Diffusion Models* — Ahmed Aamer (2026) — **DOI: [10.6084/m9.figshare.35357518](https://doi.org/10.6084/m9.figshare.35357518)**

## 🚀 Overview
**ARC-SQ** replaces traditional 1D scalar quantization (NF4, INT4/5) and calibration-heavy methods (GPTQ, AWQ) with **closed-form 3D spherical geometry**. Every 3 channel-aligned weights are grouped into a 3D vector $(x, y, z)$ and encoded directly onto a sphere using:
- **5-bit Geodesic Arc Thread** ($\cos\phi \in [-1, 1]$, encoding elevation and hemisphere without a pole bit)
- **5-bit Azimuth Angle** ($\theta \in [-\pi, \pi]$)
- **6-bit Block Radius** ($R$, scaled per 32-vector block)

Packed into a pure **16-bit (`uint16`)** aligned format (5.33 bits/weight for the 3-weight code stream; **5.67 bits/weight** including per-32-vector block radii, measured as 5.667 bits per compressed linear weight), ARC-SQ achieves **98.1% Shannon coding efficiency** on measured code streams ($H \approx 15.7\text{ bits}$ out of $16$) with **zero calibration data** and **zero training**.

---

## 🎥 Demo Video

**ARC-SQ 4.2.1 — full command walkthrough** (installed from PyPI on an RTX 2070 8GB, local models only: `arc pack` v4 & v3, `arc chat`, Python API + streaming, CPU-only run, `arc serve` with `/v1/chat/completions` + SSE, WikiText-2 PPL, entropy measurement, MoE):

![ARC-SQ 4.2.1 live command demo — autoplay](assets/ARC_SQ_421_COMMANDS_DEMO.gif)

▶ [Full-resolution MP4 (89 s, 1080p)](assets/ARC_SQ_421_COMMANDS_DEMO.mp4) · recorded command log: [`reports/session.json`](https://github.com/el3ashe2/ARC-SQ/blob/main/reports/session.json)

**Earlier demo — ARC-SQ V4 on Qwen3.5-0.8B (RTX 2070 8GB):**

https://github.com/user-attachments/assets/217cba40-8cb5-4da3-978b-b7a666120c38

---

## 📊 Verified Benchmarks (NVIDIA RTX 2070 8GB)

### 1. Cross-Architecture Results (`ARC v4`)

| Model | Type | Original Size / VRAM | ARC v4 Size / VRAM | Weight Err% | Quality / Speed |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3.5-0.8B** | Dense LLM | ~1.65 GiB | **841.6 MiB** | **5.78%** | PPL `26.00` • **136.1 tok/s decode** (67.4 end-to-end) |
| **Qwen3.5-9B** | Dense LLM | ~18.0 GiB | **6.51 GiB** | **5.74%** | PPL `12.39` • **32.8 tok/s decode** (~6.9 GiB VRAM) |
| **Qwen1.5-MoE-A2.7B** | MoE (14.3B) | ~26.68 GiB | **9.26 GiB** | **5.69%** | PPL `13.61` • **2.22 GiB VRAM** (Direct Top-K) |
| **SDXL-Turbo** | Diffusion UNet | ~6.90 GiB VRAM | **4.30 GiB VRAM** | **5.67%** | PSNR `22.75 dB` • SSIM `0.872` |

> Sizes are complete model files excluding `.cache` (SDXL-Turbo is FP16 and reports VRAM). Weight Err% and PPL match stored `benchmarks/*.json`; only the 0.8B row was re-run in the 2026-12-18 audit. Speed is steady-state decode-only tok/s: 0.8B CUDA-Graph fastgen mean 136.1 tok/s (67.4 tok/s end-to-end; 8.8 tok/s eager); the 9B value is from the previous v4 benchmark.

### 2. Zero-Shot Reasoning vs. GGUF `Q5_K_M`

| Benchmark | Qwen3.5-0.8B (ARC) | Qwen3.5-0.8B (Q5_K_M) | Qwen3.5-9B (ARC) | Qwen3.5-9B (Q5_K_M) |
| :--- | :---: | :---: | :---: | :---: |
| **AI2 ARC-Combined** | **48.22%** | 47.76% | 66.63% | **66.97%** |
| **ARC-Easy** | **57.19%** | 55.96% | — | — |
| **MMLU (Validation)** | **31.52%** | 31.20% | — | — |

> Zero-shot values are from `paper.tex`; raw lm-eval logs are not included in this repository and these benchmarks were not re-run in the 0.8B-only audit.

### 3. ARC-SQ V5 — 4D Hyperspherical / E8-D4 Lattice + Analytical Mixed Precision + ARC-KV

`--v5` selects the new format (`format: arc_v5`, container version 2). **Dense models only** (3D expert tensors are rejected with `--v5 currently supports dense models only`); v4 stays the default and v3/v4 `.arc` files keep loading unchanged.

- **4D Hopf hyperspherical H4 codec**: 4 weights → (θ1, θ2, φ, radius), decoded with exact arc-sine tables. Modes: `h4_16` (4+4+4+4 bits, 4.125 b/w), `h4_19` (5+5+4+5 = 19 bits, 4.875 b/w), `h4_20` (5+5+5+5 = 20 bits, 5.125 b/w). The low 16 bits live in a uint16 stream, the extra 3/4 bits in a packed high-bit stream, plus one fp16 block radius per 32 4D vectors.
- **D4 lattice codec**: even-parity integer 4-tuples with an optimal per-block scale (`--v5-mode d4_16`, 4.125 b/w, ~14–16% weight error on real weights; available as an alternative codec, not the default).
- **Analytical mixed precision**: per-layer sensitivity from weight statistics and projection priors chooses high/low modes under `--v5-target-bits` (default 4.5) with no calibration data (`--v5-low-mode` / `--v5-high-mode` / `--v5-mode` override).
- **ARC-KV cache**: `from arc_sq.v5_runtime import make_arc_kv_cache` quantises full-attention K/V with H4 codes while keeping linear-attention states in fp16.

Measured on Qwen3.5-0.8B, RTX 2070 8 GB (`10.0.0.78` / `arc-gpu`), 2026-12-21:

| Metric | ARC-SQ V5 | ARC-SQ V4 (audit) |
| :--- | :---: | :---: |
| `.arc` file size | **723.63 MiB** (4.501 bits/w) | 841.6 MiB |
| Weight Err% (all compressed layers) | **10.19%** | 5.78% |
| WikiText-2 PPL (4,088 tokens) | **27.3451** | 26.00 (original 25.005) |
| Decode (CUDA Graph fastgen, 96 new tokens) | **122.2 tok/s** | 136.1 tok/s |
| Prefill b1_s512 / b4_s128 (LM + full LM head) | **3209.8 / 3168.9 tok/s** | — |

V5 packing chose 160 layers at `h4_19` and 77 at `h4_16` (avg 4.501 bits/w, packed in 62.4 s); load takes ~5.5 s model-only (VRAM 724.0 MiB allocated after load).

**Full online zero-shot benchmarks (all test questions, `10.0.0.78`):**

| Benchmark | Questions | ARC-SQ V5 | Original FP16 | ARC-SQ V4 |
| :--- | ---: | :---: | :---: | :---: |
| AI2 ARC-Easy (test) | 2,376 | **78.87%** (1874) | 77.95% (1852) | 75.88% (1803) |
| AI2 ARC-Challenge (test) | 1,172 | **62.37%** (731) | 60.67% (711) | 61.09% (716) |
| MMLU (test) | 14,042 | **47.44%** (6661) | 46.67% (6554) | 45.89% (6444) |
| HellaSwag (validation) | 10,042 | 36.16% (3631) | **36.39%** (3654) | 30.49% (3062) |
| TruthfulQA MC1 (validation, shuffled choices) | 817 | 38.56% (315) | 38.07% (311) | **41.25%** (337) |

Protocol: zero-shot prompt ending in `Answer:`, answer = argmax over the logits of the option letters (` A`, ` B`, ...), batch size 32, right padding after length sorting, one forward per question. TruthfulQA MC1 always lists its true statement first, so its options were deterministically shuffled (seed 0). This is a letter-logit protocol, not the lm-eval loglikelihood harness. Full question-by-question results (question, choices, gold answer, predicted answer, probabilities, correctness) for V5 are in [`reports/v5/BENCHMARK_REPORT.md`](reports/v5/BENCHMARK_REPORT.md); full Original FP16 and V4 appendices are [`reports/v5/APPENDIX_ORIG.md.gz`](reports/v5/APPENDIX_ORIG.md.gz) and [`reports/v5/APPENDIX_V4.md.gz`](reports/v5/APPENDIX_V4.md.gz) (gzip-compressed Markdown). Raw records were generated by `scripts/bench_online.py` and the report by `scripts/make_v5_report.py`.

**Prefill / compute kernels (measured, RTX 2070 8 GB):**
- A fused H4 Triton GEMV (`M=1`) is the default CUDA decode kernel; unpack and GEMV/GEMM numerics match the PyTorch reference (<5e-4 rel err; unpack max diff 0 for h4_16/h4_19).
- For `M>1` the default prefill path dequantises each layer into a single reused fp16 scratch buffer and calls cuBLAS `F.linear`. On a 1024×3584 layer at `M=512`: **0.35 ms (5,395 GMAC/s)**. Setting `ARC_V5_PREFILL=fused` selects the fully-fused W5A16 Triton GEMM (**18.56 ms, 101 GMAC/s**); `ARC_V5_PREFILL=triton` selects the Triton W16A16 GEMM (**2.86 ms, 657 GMAC/s** vs cuBLAS 0.16 ms, 11,985 GMAC/s). Both Triton GEMM kernels are numerically verified but slower than cuBLAS on this GPU, so the scratch+cuBLAS path is the default.
- **CPU kernels**: `csrc/arc_cpu.cpp` is built by `scripts/build_cpu_kernels.sh` into scalar / AVX2 / AVX-512 shared libraries and loaded via `arc_sq.cpu_kernels`. The scalar kernel was executed on the server's Xeon W3565 (SSE4.2 only): 1024×1024 `h4_19` GEMV in 5.74 ms (rel err ≈ 3e-4 vs reference). The AVX2 and AVX-512 variants compile, but were **not executed** because this host CPU lacks AVX2/AVX-512.
- **ARC-KV test** (11-token prompt, 6 full-attention layers, 16 greedy tokens vs fp16 DynamicCache): `h4_20` matched 16/16 tokens with 102,336 B vs 319,488 B fp16 KV (**3.12× saving**); `h4_19` matched 11/16 (97,344 B, 3.28×); `h4_16` matched 4/16 (82,368 B, 3.88×). Default KV mode is `h4_20`. Real KV relative error: K/V 6.2–9.6% for `h4_20`, 6.9–11.8% for `h4_19`, 12.5–18.5% for `h4_16`.
- **Backends**: CUDA/Triton tested. ROCm uses the same PyTorch/Triton CUDA-compatible path with `torch.version.hip` backend detection, but was **not runtime-tested** (no AMD GPU was available). Metal/Vulkan are **not implemented**. The legacy fp16 loader and the scalar V5 H4 GEMV run on CPU.

```bash
arc pack --model Qwen/Qwen3.5-0.8B --out Qwen3.5-0.8B-v5.arc \
  --v5 --v5-target-bits 4.5 --compress-lm-head --quant-embed --local-files-only
arc chat --arc Qwen3.5-0.8B-v5.arc
python scripts/v5_evaluate.py --arc Qwen3.5-0.8B-v5.arc --model Qwen/Qwen3.5-0.8B --out eval_v5.json
```

---

## ⚡ Quick Start

### 0. Install

```bash
pip install "arc-sq[server,hub]"   # from PyPI: installs the `arc_sq` package + `arc` / `arc-server` commands
# extras: [dev] = pytest, [moe] = psutil+zstandard, [eval] = lm_eval, [diffusion] = diffusers+Pillow, [all] = server+moe+hub

# or from source (editable install):
git clone https://github.com/el3ashe2/ARC-SQ.git
cd ARC-SQ
pip install -e ".[server,hub]"
# or just: pip install -r requirements.txt
```

After installing you get the `arc` CLI:

```bash
arc pack --model Qwen/Qwen3.5-9B --out Qwen3.5-9B-arc.arc --r-bits 6 --compress-lm-head --quant-embed
arc chat --arc Qwen3.5-9B-arc.arc
arc serve --arc Qwen3.5-9B-arc.arc --host 0.0.0.0 --port 8092
arc pull el3ashe2/Qwen3.5-9B-arc          # download a published .arc model from Hugging Face
```

Or use it as a Python library (`pip install arc-sq`):

```python
import arc_sq

info = arc_sq.convert("Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B-arc.arc")   # HF -> .arc (v4, r_bits=6 is the default)
print(info["compressed_mib"], "MiB")

model = arc_sq.load("Qwen3.5-0.8B-arc.arc")              # == arc_sq.ARCModel(...)
print(model.chat("What is 17*23?").content)

for chunk in model.chat_stream("Explain why the sky is blue."):
    print(chunk["text"], end="", flush=True)             # chunk["type"]: "content" | "reasoning"

arc_sq.inspect("Qwen3.5-0.8B-arc.arc")["bits_per_weight"]  # header only, no model load
arc_sq.serve("Qwen3.5-0.8B-arc.arc", port=8092)            # OpenAI-compatible server
```

| Symbol | Description |
| :--- | :--- |
| `arc_sq.convert(source, output=None, **kw)` | Convert a Hugging Face model (local path or model id) to a single `.arc` file; returns file info |
| `arc_sq.load(path, device="cuda", **kw)` / `arc_sq.ARCModel` | Load a `.arc` model: `.chat()`, `.chat_stream()`, `.generate()`, `.generate_stream()`, `.warmup()`, context manager |
| `arc_sq.inspect(path)` / `arc_sq.inspect_arc(path)` | Read the `.arc` header (layers, bits/weight, tokenizer, flags) without loading weights |
| `arc_sq.serve(arc, host, port, **kw)` | Start the OpenAI-compatible HTTP server programmatically |
| `arc_sq.codec` | Pure-NumPy codec: `pack_arc_layer()`, `unpack_arc_numpy()`, `DIR_TABLE` (no torch needed) |
| `arc_sq.format` | Low-level `.arc` container: `save_arc_streaming()`, `load_arc()`, `load_arc_fused()`, `pack_arc_layer()` |
| `arc_sq.triton_gpu`, `arc_sq.torch_gpu`, `arc_sq.fused_gpu`, `arc_sq.fast_gpu`, `arc_sq.fast` | Compute backends (fused Triton kernels, pure PyTorch, Numba-CUDA, NumPy reference) |
| `arc_sq.generate`, `arc_sq.server`, `arc_sq.moe`, `arc_sq.diffusion`, `arc_sq.eval`, `arc_sq.entropy` | CUDA-Graph decoder, HTTP server, MoE, diffusion, evaluation, entropy measurement |

> **Migrating from the flat scripts:** modules moved into the `arc_sq` package in v4.1. The old top-level
> names (`arc_format.py`, `arc_lib.py`, `arc_fastgen.py`, `arc_server.py`, …) still exist in the repository as
> thin shims, so `python arc_format.py pack ...`, `import arc_format` and `import arc_lib` keep working;
> new code should import from `arc_sq`.

Tested with Python 3.10, CUDA 13, `torch 2.14`, `transformers 5.x`, `triton 3.8` on an RTX 2070 8GB. A CUDA GPU is strongly recommended; CPU (`--device cpu`) runs the same `.arc` files through the legacy fp16 loader (v4 and v3 both work, only as a slow reference) — for CPU-only use `--v3` gives ~6% smaller files because CPU speed is not decode-bound.

### 1. Convert a Hugging Face model to `.arc`

`arc pack` (same as `python -m arc_sq.format pack`) streams the safetensors shards directly into a single `.arc` file (model + tokenizer), so you do not need to load the full model in RAM.

> **Input requirement — original 16-bit checkpoints only.** ARC-SQ is a *lossless-format* compression of the original weights, so it must always start from the **original FP16 / BF16 (or FP32) safetensors** checkpoint published by the model author (e.g. `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`). **Never** run it on an already-compressed repo (GGUF, GPTQ, AWQ, FP8, INT4/INT8, bitsandbytes, compressed-tensors, …): you would be re-compressing quantization noise and the result is meaningless. `arc pack` is built for original checkpoints only — it rebuilds the architecture on the `meta` device from `config.json` and looks up each original `*.weight` tensor in the safetensors shards, so GPTQ/AWQ/GGUF repos fail on their own (missing `qweight`/`qzeros` keys → `KeyError`, or no `.safetensors` → `FileNotFoundError`). The only check it needs is a per-tensor one: a `*.weight` whose safetensors dtype is not `FP16`/`BF16`/`FP32` (e.g. FP8 `F8_E4M3` or bnb `U8`, which keep the same key name but would be cast without their scale) is refused with a clear error; `--no-streaming` also refuses a `config.json` that has a `quantization_config` (override for experiments only: `ARC_ALLOW_NON_16BIT=1`).

```bash
# Qwen3.5-9B — exact recipe behind the 6.51 GiB / 12.39 PPL row above (~9 min, ~20 GB disk for the HF download)
arc pack --model Qwen/Qwen3.5-9B --out Qwen3.5-9B-arc.arc \
  --r-bits 6 --compress-lm-head --quant-embed
# (equivalent without pip install: python -m arc_sq.format pack ...)
# v4 (--r-bits 6) is the default since v4.2; add --v3 for the legacy 15-bit format

# Qwen3.5-0.8B (~1 min)
arc pack --model Qwen/Qwen3.5-0.8B --out Qwen3.5-0.8B-arc.arc \
  --r-bits 6 --compress-lm-head --quant-embed
```

> **Naming:** converted models are named `<Model>-arc.arc` (e.g. `Qwen3.5-9B-arc.arc`). The `-arc` suffix marks the ARC-compressed file, and the file name without `.arc` is also the **model id** the server exposes — so `Qwen3.5-9B-arc.arc` appears as **`Qwen3.5-9B-arc`** in Open WebUI / Continue / the OpenAI API (override with `--served-model-name`).

| Flag | Meaning |
| :--- | :--- |
| `--r-bits 6` | **default** — ARC v4: full 16-bit code = 5 arc + 5 theta + 6 radius (uses all 16 bits, best accuracy) |
| `--v3` / `--r-bits 5` | legacy `arc_t5r5` (15-bit packed code, ~6% smaller); kept for CPU-only / legacy files |
| `--codes16` | with `--r-bits 5`: store 15-bit codes as `uint16` (faster GPU decode, +6.7% size); v4 always stores `uint16` |
| `--compress-lm-head` | ARC-compress `lm_head` as a chunked Linear (required for low-VRAM 9B / 0.8B) |
| `--quant-embed` | store `embed_tokens` as per-row Q8 (halves embedding size) |
| `--local-files-only` | use the local Hugging Face cache (offline) |
| `--zstd` / `--zstd-level N` | Zstd-compress code streams (used for MoE) |
| `--no-experts` | do not compress 3D expert tensors in MoE models |
| `--stream-shards` | download each safetensors shard from Hugging Face on demand and delete it right after packing (for huge checkpoints that do not fit on disk, e.g. Qwen4-35B-A3B ~113 GB BF16) |
| `--no-streaming` | load the whole model in RAM first (needs ~2x model size RAM) |

Notes:
- MoE models (Qwen1.5-MoE etc.) are detected automatically: 3D expert tensors are compressed per expert and loaded on demand (see `arc_sq/moe.py`).
- **Huge MoE models with lookup tables (Qwen4-35B-A3B and similar):** the packer supports
  - *fused 3D experts* (`gate_up_proj` / `down_proj` of shape `[num_experts, …]`, no per-expert `.weight` keys) — compressed per expert into the normal expert region;
  - *lookup tables* (`ngram_embedding` / `lookup_table`, e.g. Qwen4's PLE n-gram table) — stored separately in the header's `lookup_tables` section as per-row Q8 (`int8` rows + `float32` scales) instead of being loaded as a regular embedding;
  - *shard-by-shard packing* with `--stream-shards` (download → pack → delete each shard; the HF cache only keeps `config.json`/tokenizer files);
  - tokenizer loading with `trust_remote_code=True` (required by Qwen4's `Qwen4Tokenizer`).
  At load time the big tables can be kept off the GPU/RAM:
  ```bash
  # expert streams: ram (default, fastest) | disk (mmap the .arc file, only the active expert is read)
  ARC_EXPERT_STORE=disk arc chat --arc Qwen4-35B-A3B-arc.arc --prompt "Hello"
  # lookup tables: auto (default: ram if <= 4 GiB, else disk mmap) | ram | disk
  ARC_LOOKUP_STORE=disk arc serve --arc Qwen4-35B-A3B-arc.arc --port 8092
  ```
  (`expert_store=` / `lookup_store=` arguments of `load_arc_fused()` do the same in Python.)
  `ARC_EXPERT_STORE=disk` requires a `.arc` packed **without** `--zstd` (zstd-compressed streams need the whole expert region in RAM to decompress).
  For Qwen4-35B-A3B (~35B active LM + ~20B n-gram table, 56.8B BF16 params): install transformers from `main` first (`pip install git+https://github.com/huggingface/transformers.git`), then
  ```bash
  arc pack --model Qwen/Qwen4-35B-A3B --out Qwen4-35B-A3B-arc.arc \
    --r-bits 6 --compress-lm-head --quant-embed --stream-shards
  ```
  needs ~37 GB RAM during packing (Colab Pro High-RAM ~51 GB or Kaggle ~29 GB with the expert streams on disk via mmap), and the resulting `.arc` is ~40 GB. Free Colab (12.7 GB RAM) is not enough for the pack step.
- The output is a single portable `.arc` file; nothing else is needed to run it.
- Check the result with the evaluation script:
  ```bash
  python tests/qwen35_server.py --model Qwen/Qwen3.5-9B --arc Qwen3.5-9B-arc.arc \
    --skip-pack --skip-orig --skip-ollama --compress-lm-head --quant-embed --report report_9b_v4.json
  ```

### 2. Run the OpenAI-compatible server

```bash
# foreground (same as: python -m arc_sq.server --arc ...)
arc serve --arc Qwen3.5-9B-arc.arc --host 0.0.0.0 --port 8092

# or background helper (PID + logs in logs/server_<port>.log)
./start_arc_server.sh Qwen3.5-9B-arc.arc 8092
# later: ./stop_arc_server.sh 8092
```

Verify it is alive:

```bash
curl http://127.0.0.1:8092/health
curl http://127.0.0.1:8092/v1/models

# streaming chat (SSE)
curl -N http://127.0.0.1:8092/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.5-9B-arc","stream":true,"messages":[{"role":"user","content":"Explain ARC-SQ in one sentence."}]}'
```

| Endpoint | Description |
| :--- | :--- |
| `GET /health` | status + loaded model name |
| `GET /v1/models` | lists the served model id (`--served-model-name`, default = file name without `.arc`, e.g. `Qwen3.5-9B-arc`) |
| `POST /v1/chat/completions` | OpenAI chat API, `stream=true` for SSE |
| `POST /v1/completions` | OpenAI text-completion API, `stream=true` for SSE |

**Behaviour**
- **Sampling**: greedy by default (`temperature` omitted or `0`); send `temperature > 0` (and optional `top_p`) to sample.
- **Thinking mode**: off by default. Enable globally with `--thinking`, or per request with `enable_thinking: true`, `thinking: true`, or `reasoning_effort: "medium"` (also accepts `chat_template_kwargs.enable_thinking`).
- **Auth**: no API key is required; any non-empty key works for clients that demand one.
- **Idle unload**: after `--idle-timeout` seconds (default 180) the model is unloaded from VRAM and reloaded on the next request (`0` disables).

| Server flag | Default | Meaning |
| :--- | :--- | :--- |
| `--arc` | (required) | path to the `.arc` model |
| `--host` / `--port` | `127.0.0.1` / `8080` | bind address (use `0.0.0.0` to expose on LAN) |
| `--served-model-name` | file name without `.arc` (e.g. `Qwen3.5-9B-arc`) | model id shown to clients |
| `--max-new-tokens` | `auto` | default max output tokens (`auto` = tuned from free VRAM) |
| `--max-prompt-tokens` | `auto` | max prompt tokens kept |
| `--max-new-cap` | `auto` | hard cap on per-request `max_tokens` |
| `--idle-timeout` | `180` | seconds before unloading the model (0 = never) |
| `--ollama-url` | `http://127.0.0.1:11434` | Ollama API used to auto-unload models when VRAM is low (empty = off) |
| `--embed-cpu` | off | keep Q8 `embed_tokens` on CPU to save VRAM |
| `--no-graph` | off | disable CUDA Graph (eager decode, slower) |
| `--thinking` | off | enable thinking mode by default |
| `--no-warmup` / `--quiet` | off | skip warmup / less logging |

### 3. Connect Open WebUI

**Option A — Docker (recommended)**

```bash
docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data --name open-webui \
  ghcr.io/open-webui/open-webui:main
```

Open `http://localhost:3000`, create the admin account, then:

1. **Settings → Connections → OpenAI API**
2. **Base URL**: `http://host.docker.internal:8092/v1` (server on the same machine; `--add-host` above makes this work on Linux too) or `http://<server-ip>:8092/v1` if the server runs on another machine.
3. **API Key**: any non-empty string, e.g. `arc` (the server does not validate it, but Open WebUI requires a non-empty key).
4. Click **Save** (✔), then refresh the model list at the top of the chat and pick **`Qwen3.5-9B-arc`** — the `.arc` file name without the extension (or your `--served-model-name`).

Streaming works out of the box (SSE). If the server is on a remote host, start it with `--host 0.0.0.0` and open the firewall, or tunnel it locally:

```bash
ssh -N -L 8092:127.0.0.1:8092 user@server-ip
# then use http://host.docker.internal:8092/v1 as the Base URL
```

**Option B — pip**

```bash
pip install open-webui
open-webui serve          # http://localhost:8080
```

Use the same connection settings (`http://localhost:8092/v1`, key `arc`).

> First request after idle waits for the model to load (~16 s for 9B, ~6 s for 0.8B) and warm up; keep the chat open and subsequent tokens stream at the speeds in the benchmark table.

### 4. Connect Continue (VS Code)

Add to `~/.continue/config.yaml`:

```yaml
models:
  - name: ARC-SQ Qwen3.5-9B
    provider: openai
    model: Qwen3.5-9B-arc
    apiBase: http://localhost:8092/v1
    apiKey: arc
    roles: [chat, edit, apply]
```

### 5. Use any OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8092/v1", api_key="arc")
stream = client.chat.completions.create(
    model="Qwen3.5-9B-arc",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### Troubleshooting

- **CUDA out of memory**: stop Ollama models (`--ollama-url` unloads them automatically before loading), add `--embed-cpu`, or use a smaller model. 9B needs ~6.9 GiB VRAM; 0.8B ~1.1 GiB.
- **Empty model list in Open WebUI**: test `curl http://<base-host>:8092/v1/models` from the machine running Open WebUI; inside Docker, `127.0.0.1` is the container itself — use `host.docker.internal` or the host IP.
- **`causal_conv1d` fallback warning**: harmless, transformers uses its reference PyTorch path.
- **Slow first token**: model is loading/warming up after idle unload; set `--idle-timeout 0` to keep it resident.
- **Truncated answers**: raise `--max-new-tokens` (or `max_tokens` in the request); with thinking mode on, most tokens go to reasoning.

---

## ☁️ Convert, Benchmark & Publish on Colab / Kaggle (no local GPU or upload needed)

`scripts/arc_hf_pipeline.py` does the whole pipeline **on the cloud machine** — downloads a Hugging Face model, packs it to `.arc`, measures Weight Err%, WikiText-2 perplexity, decode tok/s and VRAM, writes a model card, and uploads everything to Hugging Face Hub (so a slow local upload connection is never needed):

```bash
# on Colab (T4 16GB) or Kaggle (GPU T4, Internet on):
git clone https://github.com/el3ashe2/ARC-SQ.git && cd ARC-SQ
pip install -e ".[server,hub,moe]"
export HF_TOKEN=hf_xxx        # write token from https://huggingface.co/settings/tokens

python scripts/arc_hf_pipeline.py \
  --model Qwen/Qwen3.5-4B --repo el3ashe2/Qwen3.5-4B-arc --hf-token $HF_TOKEN --cleanup

# several models in one run:
python scripts/arc_hf_pipeline.py --model Qwen/Qwen3.5-4B Qwen/Qwen3.5-2B --hf-user el3ashe2
```

Or open [`notebooks/ARC_SQ_Colab.ipynb`](notebooks/ARC_SQ_Colab.ipynb) in Colab: set `MODELS`, add `HF_TOKEN` in Colab **Secrets**, run all cells. The same notebook works on Kaggle.

- Output on the cloud disk: `arc_work/<Model>-arc.arc`, `report_<Model>.json`, `MODEL_CARD_<Model>.md`; uploaded repo: `https://huggingface.co/<user>/<Model>-arc`.
- **Original 16-bit checkpoints only:** before downloading, the pipeline validates the repo via the Hugging Face API — it refuses repos with no `.safetensors`, repos containing `.gguf` files, a `quantization_config` in `config.json`, or `safetensors.parameters` dtypes outside `F16`/`BF16`/`F32` (so it fails fast instead of downloading a multi-GB quantized repo that `arc pack` could never use); it only accepts **FP16 / BF16 (or FP32) safetensors** such as `Qwen/Qwen3.5-4B`. After download it re-checks the local `.safetensors` headers. `--allow-non-16bit` overrides the check (not recommended).
- Useful flags: `--skip-upload`, `--skip-eval`, `--skip-weight-err`, `--resume`, `--private`, `--r-bits 5|6`, `--extra-pack-args "--zstd"` (MoE), `--stream-shards` (shard-by-shard download+delete for huge checkpoints like `Qwen/Qwen4-35B-A3B`), `--cleanup` (delete the downloaded HF model after packing).
- What fits a free T4 (16 GB): Qwen3.5-0.8B / 2B / 4B / 9B and 14B-class dense models (~10 GB `.arc`); 27B (~19 GB `.arc`) does not fit. Huge MoE models need Colab Pro High-RAM (or Kaggle with `ARC_EXPERT_STORE=disk` / `ARC_LOOKUP_STORE=disk` mmap offload); the pipeline's weight-error check is skipped in `--stream-shards` mode because the original tensors are deleted shard by shard.

---

## 📁 Repository Layout

| Path | Description |
| :--- | :--- |
| `arc_sq/__init__.py` | Public Python API (`arc_sq.load`, `convert`, `inspect`, `serve`, `ARCModel`, `__version__`) |
| `arc_sq/header.py` | Torch-free `.arc` header reader (`inspect_arc`, `read_arc_header`) |
| `arc_sq/codec.py` | Torch-free NumPy codec: codebook `DIR_TABLE`, `pack_arc_layer()`, `unpack_arc_numpy()` |
| `arc_sq/format.py` | `.arc` container: pack / load / streaming, ARC v4 (default, `--r-bits 6`) and legacy v3 (`--v3` / `--r-bits 5`), Q8 embedding, lm_head compression, `arc` CLI |
| `arc_sq/api.py` | High-level `ARCModel` (chat / streaming / generate), `convert()`, `load()` |
| `arc_sq/fast.py` | Bit packing + NumPy / Numba CPU reference unpacker |
| `arc_sq/fast_gpu.py`, `arc_sq/fused_gpu.py` | Legacy Numba-CUDA kernels kept as fallback |
| `arc_sq/triton_gpu.py` | Fused Triton kernels: split-K vector GEMV, element GEMV, tile unpack |
| `arc_sq/torch_gpu.py` | Pure PyTorch GPU backend (`TorchArcLinear`, `ChunkedArcLinear`, `Q8Embedding`) |
| `arc_sq/generate.py` | Decode engine with CUDA Graph + `StaticCache` (greedy / streaming) |
| `arc_sq/server.py` | OpenAI-compatible streaming API server (`/v1`), `serve()` helper |
| `arc_sq/moe.py` | MoE support: expert tensors packed as 3D ARC tensors, Direct Top-K, Zstd streams |
| `arc_sq/diffusion.py` | Diffusion UNet compression (`SDXL-Turbo`, 743 layers) |
| `arc_sq/entropy.py` | Shannon entropy measurement of ARC code streams (handles Zstd payloads) |
| `arc_sq/eval.py` | Evaluation: PPL, Weight Err%, zero-shot benchmarks (lm-eval) |
| `arc_*.py`, `entropy_measure.py` (repo root) | Backward-compatibility shims re-exporting the old flat module names (deprecated) |
| `tests/` | pytest suite (`tests/test_*.py`) + manual GPU evaluation script `tests/qwen35_server.py` |
| `pyproject.toml` | Package metadata for [`arc-sq`](https://pypi.org/project/arc-sq/) on PyPI: `pip install "arc-sq[server,hub]"` (or `-e ".[server,hub]"` from source) gives the `arc_sq` package and the `arc` / `arc-server` CLI |
| `start_arc_server.sh`, `stop_arc_server.sh` | Background server launcher / stopper (logs in `logs/server_<port>.log`) |
| `requirements.txt` | Python dependencies (core + server; optional extras listed in comments) |
| `ARC_Qwen3.5_results.md` | Full experiment log and measured results (Arabic) |
| `paper.tex` | LaTeX source of the ARC-SQ paper (DOI: 10.6084/m9.figshare.35357518) |
| `benchmarks/` | Final JSON reports for v4 (0.8B, 9B, MoE, vision, entropy) |
| `assets/` | Visual comparison images (`orig_img.png`, `arc_v4_img.png`) + 4.2.1 command demo (`ARC_SQ_421_COMMANDS_DEMO.gif` / `.mp4`) |
| `reports/` | Recorded 4.2.1 demo session (`session.json`, `ppl_v4.json`, `entropy_v4.json`, `server.log`) |
| `scripts/arc_hf_pipeline.py` | Cloud pipeline: HF download → pack → Weight Err%/PPL/tok/s → HF Hub upload |
| `notebooks/ARC_SQ_Colab.ipynb` | Colab / Kaggle notebook wrapper around the pipeline |
| `wikitext2_test.txt` | WikiText-2 test split used for perplexity evaluation |
| `CITATION.cff` | Citation metadata (author, DOI, license) for GitHub's "Cite this repository" |

---

## 📄 Citation

If you use ARC-SQ in your research or software, please cite the paper (DOI: [10.6084/m9.figshare.35357518](https://doi.org/10.6084/m9.figshare.35357518)). Citation metadata is also provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{aamer2026arcsq,
  author       = {Aamer, Ahmed},
  title        = {ARC-SQ: Calibration-Free 3D Analytical Spherical Vector Quantization
                  for Dense, MoE, and Diffusion Models},
  year         = {2026},
  month        = dec,
  publisher    = {Figshare},
  doi          = {10.6084/m9.figshare.35357518},
  url          = {https://doi.org/10.6084/m9.figshare.35357518}
}
```

---

## 🖼️ Vision Compression (`SDXL-Turbo` UNet — 743 Layers)

| Original (`FP16`) | ARC-SQ v4 (`5+5+6` bit, 4.3 GiB VRAM) |
| :---: | :---: |
| ![Original](assets/orig_img.png) | ![ARC v4](assets/arc_v4_img.png) |


Ahmed Aamer
