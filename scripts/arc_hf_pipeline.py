#!/usr/bin/env python3
"""ARC-SQ cloud pipeline: HF model -> .arc -> benchmarks -> Hugging Face Hub upload.

Runs on Google Colab / Kaggle / any CUDA machine. No local upload needed:
the big .arc file is produced and uploaded from the cloud machine itself.

Example (Colab / Kaggle):
    python scripts/arc_hf_pipeline.py \
        --model Qwen/Qwen3.5-4B --repo el3ashe2/Qwen3.5-4B-arc \
        --hf-token $HF_TOKEN

Multiple models in one run:
    python scripts/arc_hf_pipeline.py --model Qwen/Qwen3.5-4B Qwen/Qwen3.5-2B --hf-user el3ashe2
"""
import argparse
import gc
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def log(*a):
    print(*a, flush=True)


def default_workdir():
    for d in ("/content/arc_work", "/kaggle/working/arc_work"):
        if os.path.isdir(os.path.dirname(d)):
            return d
    return str(ROOT / "arc_work")


def sha256_file(path, chunk=16 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_cmd(cmd, log_path):
    log("$", " ".join(str(c) for c in cmd))
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        return subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT).returncode


def read_header(arc_path):
    with open(arc_path, "rb") as f:
        magic = f.read(8)
        if magic != b"ARCFMT01":
            raise SystemExit(f"not an .arc file: {arc_path}")
        (hlen,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(hlen).decode("utf-8"))


# --------------------------------------------------------------------------
# 0) Validate: only original FP16/BF16 safetensors checkpoints are accepted
# --------------------------------------------------------------------------
ALLOWED_DTYPES = {"F16", "BF16", "F32"}


def _local_safetensors_dtypes(model_dir, max_files=3):
    """Read only the JSON header of the first safetensors shards (cheap)."""
    dtypes = set()
    shards = sorted(Path(model_dir).glob("*.safetensors"))[:max_files]
    for sh in shards:
        with open(sh, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            dt = v.get("dtype")
            if dt:
                dtypes.add(dt)
    return dtypes


def validate_original_model(model_id, allow_non_16bit=False):
    """Refuse already-quantized repos (GGUF/GPTQ/AWQ/FP8/INT4/INT8...).

    ARC-SQ must always compress the original FP16/BF16 safetensors weights.
    """
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(model_id, files_metadata=False)
    files = [s.rfilename for s in (info.siblings or [])]
    st = [f for f in files if f.endswith(".safetensors")]
    gg = [f for f in files if f.endswith(".gguf")]
    problems = []
    if gg:
        problems.append(f"repo contains {len(gg)} .gguf file(s)")
    if not st:
        problems.append("no .safetensors files found")
    try:
        cfg = json.loads(Path(hf_hub_download(model_id, "config.json")).read_text())
        qc = cfg.get("quantization_config")
        if qc:
            problems.append(f"config.json has quantization_config={qc}")
    except Exception as e:
        log(f"[validate] warning: could not read config.json ({e})")
    meta = getattr(info, "safetensors", None) or {}
    params = meta.get("parameters") if isinstance(meta, dict) else None
    if params:
        dtypes = set(params.keys())
        bad = dtypes - ALLOWED_DTYPES
        if bad:
            problems.append(f"non-16-bit safetensors dtypes: {sorted(bad)}")
        if not (dtypes & {"F16", "BF16"}):
            problems.append(f"no FP16/BF16 weights: {sorted(dtypes)}")
    if problems:
        msg = ("[validate] refusing model (must be the original FP16/BF16 safetensors checkpoint): "
               + "; ".join(problems))
        if allow_non_16bit:
            log(msg + "  [allowed by --allow-non-16bit]")
        else:
            raise SystemExit(msg + "\n  Use e.g. Qwen/Qwen3.5-4B (not -FP8 / -GPTQ-Int4 / GGUF repos).")
    log(f"[validate] OK: safetensors dtypes={sorted(params.keys()) if params else 'unknown'}")
    return True


# --------------------------------------------------------------------------
# 1) Download model
# --------------------------------------------------------------------------
def download_model(model_id, models_dir):
    from huggingface_hub import snapshot_download
    name = model_id.split("/")[-1]
    dst = Path(models_dir) / name
    if dst.exists() and any(dst.glob("*.safetensors")):
        log(f"[download] already present: {dst}")
        return str(dst)
    log(f"[download] {model_id} -> {dst}")
    t0 = time.perf_counter()
    snapshot_download(repo_id=model_id, local_dir=str(dst))
    log(f"[download] done in {time.perf_counter()-t0:.1f}s")
    return str(dst)


# --------------------------------------------------------------------------
# 2) Pack
# --------------------------------------------------------------------------
def pack_arc(model_dir, arc_path, r_bits=6, extra_args="", stream_shards=False):
    cmd = [sys.executable, "-m", "arc_format", "pack",
           "--model", str(model_dir), "--out", str(arc_path),
           "--r-bits", str(r_bits), "--compress-lm-head", "--quant-embed"]
    if stream_shards:
        cmd += ["--stream-shards"]
    if extra_args:
        cmd += extra_args.split()
    t0 = time.perf_counter()
    rc = run_cmd(cmd, str(Path(arc_path).with_suffix(".pack.log")))
    if rc != 0 or not Path(arc_path).exists():
        raise SystemExit(f"pack failed (rc={rc}); see {arc_path}.pack.log")
    log(f"[pack] done in {time.perf_counter()-t0:.1f}s -> {arc_path} ({Path(arc_path).stat().st_size/2**20:.1f} MiB)")
    return time.perf_counter() - t0


# --------------------------------------------------------------------------
# 3) Weight reconstruction error
# --------------------------------------------------------------------------
def weight_error(model_dir, arc_path, hdr, device):
    import numpy as np
    import torch
    from safetensors import safe_open
    import arc_format

    if hdr.get("zstd"):
        log("[weight_err] skipped (zstd-compressed payload)")
        return None
    files = sorted(Path(model_dir).glob("*.safetensors"))
    idx = Path(model_dir) / "model.safetensors.index.json"
    wmap = json.loads(idx.read_text())["weight_map"] if idx.exists() else None
    sq_err, sq_orig = 0.0, 0.0
    handles = {}
    cache_key, cache_t = None, None
    CHUNK_ELEMS = 32 * 1024 * 1024
    torch.cuda.empty_cache()
    unpacker = arc_format.make_unpacker(arc_format.DIR_TABLE, device=device)
    t0 = time.perf_counter()
    with open(arc_path, "rb") as f:
        f.read(8)
        (hlen,) = struct.unpack("<Q", f.read(8))
        f.read(hlen)
        payload_start = f.tell()
        for layer in hdr["layers"]:
            name = layer["name"]
            key = name + ".weight"
            if wmap is not None and key not in wmap and name == "lm_head":
                for alt in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight",
                            "language_model.embed_tokens.weight"):
                    if alt in wmap:
                        key = alt
                        break
            if wmap is not None and key not in wmap:
                log(f"  [weight_err] skip missing {key}")
                continue
            fn = str(Path(model_dir) / wmap[key]) if wmap else str(files[0])
            if fn not in handles:
                handles[fn] = safe_open(fn, framework="pt", device="cpu")
            if key != cache_key:
                cache_key = key
                cache_t = handles[fn].get_tensor(key)
            w_cpu = cache_t
            out_dim, in_dim = layer["shape"]
            f.seek(payload_start + layer["stream_off"])
            stream = np.zeros(layer["stream_size"] + 128, dtype=np.uint8)
            stream[:layer["stream_size"]] = np.frombuffer(f.read(layer["stream_size"]), dtype=np.uint8)
            f.seek(payload_start + layer["rmax_off"])
            rmax = np.frombuffer(f.read(layer["rmax_size"]), dtype=np.float32).copy()
            stream_t = torch.from_numpy(stream).to(device)
            rmax_t = torch.from_numpy(rmax).to(device)
            rows_chunk = max(1, min(out_dim, CHUNK_ELEMS // in_dim))
            rec16 = torch.empty((rows_chunk, in_dim), dtype=torch.float16, device=device)
            for o0 in range(0, out_dim, rows_chunk):
                rows = min(rows_chunk, out_dim - o0)
                out_view = rec16[:rows]
                unpacker.unpack_into_f16_tile(stream_t, rmax_t, out_view, out_dim, o0,
                                              code_bits=int(layer.get("code_bits", 15)))
                w_orig = w_cpu[o0:o0 + rows].float().to(device)
                rec = out_view.float()
                sq_err += float(((w_orig - rec) ** 2).sum().item())
                sq_orig += float((w_orig ** 2).sum().item())
                del w_orig, rec
            del stream_t, rmax_t, rec16
            torch.cuda.empty_cache()
    err = float(np.sqrt(sq_err / max(sq_orig, 1e-30)) * 100.0)
    log(f"[weight_err] {err:.2f}% in {time.perf_counter()-t0:.1f}s")
    return err


# --------------------------------------------------------------------------
# 4) PPL + generation + decode speed
# --------------------------------------------------------------------------
def _hidden_states(model, ids):
    inner = model.model
    lm = getattr(inner, "language_model", inner)
    try:
        out = lm(input_ids=ids, use_cache=False)
    except TypeError:
        out = lm(input_ids=ids)
    hs = getattr(out, "last_hidden_state", None)
    if hs is None:
        hs = out[0]
    return hs[0, :-1]


def _eval_text():
    p = ROOT / "wikitext2_test.txt"
    if not p.exists():
        import urllib.request
        url = "https://raw.githubusercontent.com/el3ashe2/ARC-SQ/main/wikitext2_test.txt"
        log(f"[eval] downloading {url}")
        urllib.request.urlretrieve(url, str(p))
    return p.read_text(encoding="utf-8")


def eval_and_bench(arc_path, device, eval_tokens=4096, window=512, gen_tokens=64, chunk_vocab=8192):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from arc_format import load_arc_fused
    from arc_fastgen import graph_generate
    from arc_torch_gpu import ChunkedArcLinear

    res = {}
    t0 = time.perf_counter()
    model, tok, stats = load_arc_fused(arc_path, device=device, with_tokenizer=True,
                                       verbose=False, return_stats=True)
    res["load_s"] = time.perf_counter() - t0
    res["load_stats"] = stats
    free_m, total_m = torch.cuda.mem_get_info()
    res["vram_mib"] = (total_m - free_m) / 2**20
    log(f"[eval] loaded in {res['load_s']:.1f}s | VRAM {res['vram_mib']:.0f} MiB")
    model.eval()

    # ---- PPL (WikiText-2, HF-style logsumexp over lm_head chunks) ----
    text = _eval_text()
    all_ids = tok(text[:60000], return_tensors="pt").input_ids[0]
    n_use = min(eval_tokens, (all_ids.numel() // window) * window)
    eval_ids = all_ids[:n_use]
    head = model.lm_head
    chunked = isinstance(head, ChunkedArcLinear)
    nll, n_tok = 0.0, 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, eval_ids.numel(), window):
            ids = eval_ids[s:s + window].unsqueeze(0).to(device)
            h = _hidden_states(model, ids)
            tgt = ids[0, 1:]
            if chunked:
                lse = torch.full((window - 1,), float("-inf"), device=device, dtype=torch.float32)
                tgt_logit = torch.zeros(window - 1, device=device, dtype=torch.float32)
                for o0 in range(0, head.out_dim, chunk_vocab):
                    o1 = min(o0 + chunk_vocab, head.out_dim)
                    w = head.ops.get_scratch(o1 - o0, head.in_dim)
                    head.ops.unpacker.unpack_into_f16_tile(
                        head.stream, head.r_max, w, head.out_dim, o0,
                        code_bits=int(getattr(head, "code_bits", 15)))
                    lg = F.linear(h, w).float()
                    lse = torch.logaddexp(lse, torch.logsumexp(lg, dim=-1))
                    m = (tgt >= o0) & (tgt < o1)
                    if m.any():
                        idx = torch.nonzero(m, as_tuple=False).squeeze(1)
                        tgt_logit[idx] = lg[idx, tgt[idx] - o0]
                    del lg
                loss = float((lse - tgt_logit).mean().item())
            else:
                lg = head(h).float()
                loss = float(F.cross_entropy(lg, tgt).item())
            nll += loss * ids.numel()
            n_tok += ids.numel()
    res["ppl"] = float(np.exp(nll / n_tok))
    res["ppl_tokens"] = int(n_use)
    res["ppl_s"] = time.perf_counter() - t0
    log(f"[eval] PPL = {res['ppl']:.3f} ({res['ppl_s']:.1f}s, {n_use} tokens)")

    # ---- Generation + decode speed (CUDA Graph, 2 calls) ----
    prompt = "Explain in two sentences why the sky is blue."
    try:
        txt = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      tokenize=False, add_generation_prompt=True)
    except Exception:
        txt = prompt
    ids = tok([txt], return_tensors="pt").input_ids
    eos = tok.eos_token_id
    calls = []
    sample = ""
    for r in range(2):
        out, st = graph_generate(model, ids, max_new_tokens=gen_tokens, eos_token_id=eos,
                                 verbose=False)
        calls.append({"time_s": st.get("time_s"), "decode_tok_s": st.get("decode_tok_s"),
                      "mode": st.get("mode"), "n_tok": int(out.numel())})
        if r == 1:
            sample = tok.decode(out, skip_special_tokens=True)
        log(f"[bench] call{r}: {st}")
    res["gen"] = calls
    res["sample"] = sample[:400]
    free_m, total_m = torch.cuda.mem_get_info()
    res["vram_after_mib"] = (total_m - free_m) / 2**20
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


# --------------------------------------------------------------------------
# 5) Model card + upload
# --------------------------------------------------------------------------
CARD = """---
license: {license}
base_model: {base_model}
tags:
  - arc-sq
  - quantization
  - vector-quantization
  - compressed-models
  - {family}
---

# {name} — ARC-SQ v4 (`{r_bits}` bit code)

ARC-SQ compressed version of **[{base_model}](https://huggingface.co/{base_model})** using
calibration-free 3D analytical spherical vector quantization (5 arc + 5 theta + {r_bits} radius bits).
It runs with the [ARC-SQ](https://github.com/el3ashe2/ARC-SQ) inference engine
(fused Triton kernels + CUDA Graph) and exposes an OpenAI-compatible server.

**Paper:** [10.6084/m9.figshare.35357518](https://doi.org/10.6084/m9.figshare.35357518) — Ahmed Aamer

## Files

| File | Size | SHA256 |
| :--- | ---: | :--- |
| `{arc_name}` | {size_mib:.1f} MiB | `{sha256}` |

## Measured results (v4, `--r-bits {r_bits} --compress-lm-head --quant-embed`)

| Metric | Value |
| :--- | :--- |
| Hardware | {gpu} |
| Weight reconstruction error | {weight_err} |
| Perplexity (WikiText-2, {ppl_tokens} tokens) | **{ppl}** |
| Decode speed (CUDA Graph, greedy) | **{tok_s} tok/s** |
| VRAM used | {vram_mib:.0f} MiB |
| Load time | {load_s:.1f} s |

{report_table}

## Usage

```bash
pip install "git+https://github.com/el3ashe2/ARC-SQ.git#egg=arc-sq[server,hub]"
# or: git clone https://github.com/el3ashe2/ARC-SQ && cd ARC-SQ && pip install -e ".[server,hub]"

arc pull {repo}                     # downloads {arc_name} to ~/.cache/arc-sq/models
arc serve --arc ~/.cache/arc-sq/models/{arc_name} --host 0.0.0.0 --port 8092
# then connect Open WebUI / Continue to http://localhost:8092/v1 (API key: any string)
```

Python:

```python
from arc_format import load_arc_fused
from arc_fastgen import graph_generate
model, tok, _ = load_arc_fused("~/.cache/arc-sq/models/{arc_name}", with_tokenizer=True, return_stats=True)
ids = tok(["Explain ARC-SQ in one sentence."], return_tensors="pt").input_ids
out, stats = graph_generate(model, ids, max_new_tokens=64, eos_token_id=tok.eos_token_id)
print(tok.decode(out, skip_special_tokens=True))
```

## License & attribution

This is a compressed derivative of `{base_model}`. The ARC-SQ code is Apache-2.0;
the weights follow the license of the base model ({license_note}).

## Citation

```bibtex
@misc{{aamer2026arcsq,
  author = {{Aamer, Ahmed}},
  title  = {{ARC-SQ: Calibration-Free 3D Analytical Spherical Vector Quantization for Dense, MoE, and Diffusion Models}},
  year   = {{2026}},
  doi    = {{10.6084/m9.figshare.35357518}},
  url    = {{https://doi.org/10.6084/m9.figshare.35357518}}
}}
```
"""

LICENSE_NOTES = {
    "apache-2.0": "Apache-2.0",
    "other": "see the base model card for its license terms",
}


def guess_license(base_model):
    m = base_model.lower()
    if "qwen3.5" in m or "qwen4" in m or "qwen3" in m:
        return "apache-2.0"
    if "qwen1.5-moe" in m or "sdxl" in m or "qwen2.5" in m:
        return "other"
    return "other"


def build_card(report, args, arc_path, sha, repo):
    name = args.model_id.split("/")[-1]
    gen = report.get("eval", {}).get("gen", [])
    tok_s = None
    for c in gen:
        if c.get("decode_tok_s"):
            tok_s = c["decode_tok_s"]
    wt = report.get("weight_err_pct")
    ppl = report.get("eval", {}).get("ppl")
    rows = []
    if report.get("file_bytes"):
        rows.append(f"| .arc file size | {report['file_bytes']/2**20:.1f} MiB ({report['file_bytes']/2**30:.2f} GiB) |")
    if report.get("bits_per_weight"):
        rows.append(f"| bits / weight (incl. block scales) | {report['bits_per_weight']:.3f} |")
    if wt is not None:
        rows.append(f"| Weight Err% | {wt:.2f}% |")
    if report.get("pack_s"):
        rows.append(f"| Pack time | {report['pack_s']:.1f} s |")
    rows.append(f"| Generation sample | `{report.get('eval', {}).get('sample', '').replace('`', '')[:200]}` |")
    return CARD.format(
        license=report.get("license", "other"),
        license_note=LICENSE_NOTES.get(report.get("license", "other"), "see base model"),
        base_model=args.model_id,
        family=args.model_id.split("/")[0].lower(),
        name=name, r_bits=args.r_bits,
        arc_name=Path(arc_path).name, size_mib=report["file_bytes"] / 2**20, sha256=sha,
        gpu=report.get("gpu", "CUDA GPU"),
        weight_err=(f"{wt:.2f}%" if wt is not None else "n/a"),
        ppl=(f"{ppl:.3f}" if ppl is not None else "n/a"),
        ppl_tokens=report.get("eval", {}).get("ppl_tokens", 0),
        tok_s=(f"{tok_s:.1f}" if tok_s else "n/a"),
        vram_mib=report.get("eval", {}).get("vram_mib", 0.0),
        load_s=report.get("eval", {}).get("load_s", 0.0),
        report_table="\n".join(rows),
        repo=repo,
    )


def upload_all(repo, token, files, card_text, workdir, private=False):
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    log(f"[upload] creating/updating repo {repo}")
    api.create_repo(repo_id=repo, repo_type="model", exist_ok=True, private=private)
    card_path = Path(workdir) / "MODEL_CARD.md"
    card_path.write_text(card_text, encoding="utf-8")
    api.upload_file(path_or_fileobj=str(card_path), path_in_repo="README.md", repo_id=repo,
                    commit_message="Add ARC-SQ model card")
    for remote, local in files.items():
        log(f"[upload] {local} -> {repo}/{remote}")
        t0 = time.perf_counter()
        api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=repo,
                        commit_message=f"Add {remote}")
        log(f"[upload] done in {time.perf_counter()-t0:.1f}s")
    log(f"[upload] https://huggingface.co/{repo}")


# --------------------------------------------------------------------------
# main per-model flow
# --------------------------------------------------------------------------
def process_model(model_id, args):
    import torch
    if getattr(args, "hf_token", None):
        os.environ.setdefault("HF_TOKEN", args.hf_token)
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    models_dir = workdir / "models"
    models_dir.mkdir(exist_ok=True)

    name = model_id.split("/")[-1]
    repo = args.repo if (args.repo and len(args.model) == 1) else f"{args.hf_user}/{name}-arc"
    arc_name = args.arc_name if (args.arc_name and len(args.model) == 1) else f"{name}-arc.arc"
    arc_path = workdir / arc_name
    log(f"\n========== {model_id} -> {repo} ==========")

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    report = {"model_id": model_id, "repo": repo, "arc_name": arc_name, "gpu": gpu,
              "r_bits": args.r_bits, "flags": "--compress-lm-head --quant-embed " + (args.extra_pack_args or ""),
              "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 0) validate original FP16/BF16 safetensors
    if not (args.skip_pack and arc_path.exists()):
        validate_original_model(model_id, allow_non_16bit=args.allow_non_16bit)

    # 1) download (or fetch shards on demand when --stream-shards)
    stream_shards = bool(getattr(args, "stream_shards", False))
    if stream_shards:
        report["flags"] = (report["flags"] + " --stream-shards").strip()
    model_dir = None
    if not (args.skip_pack and arc_path.exists()):
        if stream_shards:
            log("[download] skipped (--stream-shards: shards fetched on demand during packing)")
        else:
            model_dir = download_model(model_id, models_dir)
            dt = _local_safetensors_dtypes(model_dir)
            report["safetensors_dtypes"] = sorted(dt)
            bad = dt - ALLOWED_DTYPES
            if bad or not (dt & {"F16", "BF16"}):
                msg = f"[validate] local weights are not FP16/BF16: {sorted(dt)}"
                if args.allow_non_16bit:
                    log(msg + " [allowed by --allow-non-16bit]")
                else:
                    raise SystemExit(msg + " — refusing to compress a quantized checkpoint")
            log(f"[validate] local safetensors dtypes={sorted(dt)}")
    # 2) pack
    if arc_path.exists() and args.resume:
        log(f"[pack] resume: using existing {arc_path}")
    elif not args.skip_pack:
        report["pack_s"] = pack_arc(model_dir if model_dir is not None else model_id,
                                    arc_path, args.r_bits, args.extra_pack_args,
                                    stream_shards=stream_shards)
    if not arc_path.exists():
        raise SystemExit(f"missing {arc_path}")
    hdr = read_header(arc_path)
    report["file_bytes"] = arc_path.stat().st_size
    report["compressed_bytes"] = hdr["compressed_bytes"]
    n_lin_w = sum(l["n"] for l in hdr["layers"])
    report["n_linear_weights"] = n_lin_w
    report["bits_per_weight"] = hdr["compressed_bytes"] * 8.0 / n_lin_w
    report["license"] = args.license or guess_license(model_id)
    log(f"[info] file {report['file_bytes']/2**20:.1f} MiB | bits/w {report['bits_per_weight']:.3f} | license {report['license']}")

    # 3) weight error (needs original safetensors on disk)
    if not args.skip_weight_err and model_dir is not None:
        report["weight_err_pct"] = weight_error(model_dir, str(arc_path), hdr, args.device)
    elif not args.skip_weight_err:
        log("[weight_err] skipped (no local safetensors dir — stream-shards mode)")

    # 4) eval + bench
    if not args.skip_eval:
        report["eval"] = eval_and_bench(str(arc_path), args.device, eval_tokens=args.ppl_tokens,
                                        gen_tokens=args.gen_tokens)

    # 5) checksum
    sha = sha256_file(arc_path)
    report["sha256"] = sha

    # 6) report + model card
    (workdir / f"report_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    card = build_card(report, args, str(arc_path), sha, repo)
    (workdir / f"MODEL_CARD_{name}.md").write_text(card, encoding="utf-8")
    log(f"[report] {workdir / f'report_{name}.json'}")

    # 7) upload
    token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if args.skip_upload:
        log("[upload] skipped (--skip-upload)")
    elif not token:
        log("[upload] no token (--hf-token or HF_TOKEN); files kept locally in " + str(workdir))
    else:
        try:
            upload_all(repo, token, {arc_name: arc_path,
                                     f"benchmarks/report_{name}.json": workdir / f"report_{name}.json"},
                       card, workdir, private=args.private)
            report["uploaded"] = True
        except Exception as e:
            log(f"[upload] FAILED: {type(e).__name__}: {e}")
            report["uploaded"] = False
            report["upload_error"] = f"{type(e).__name__}: {e}"
            (workdir / f"report_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 8) cleanup
    if args.cleanup and model_dir and not args.keep_model:
        log(f"[cleanup] removing {model_dir}")
        shutil.rmtree(model_dir, ignore_errors=True)
    if args.cleanup and report.get("uploaded"):
        pass  # keep the .arc so the user can inspect/download it from the cloud disk
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main():
    ap = argparse.ArgumentParser(description="ARC-SQ: download -> pack -> eval -> upload to HF")
    ap.add_argument("--model", nargs="+", required=True, help="HF model id(s), e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--repo", default=None, help="HF repo id (single model only)")
    ap.add_argument("--arc-name", default=None, help="file name inside repo (single model only)")
    ap.add_argument("--hf-user", default="el3ashe2")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--r-bits", type=int, default=6, choices=[5, 6])
    ap.add_argument("--extra-pack-args", default="", help="e.g. '--zstd' for MoE")
    ap.add_argument("--license", default=None, help="override HF license tag (apache-2.0 / other)")
    ap.add_argument("--ppl-tokens", type=int, default=4096)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow-non-16bit", action="store_true",
                    help="bypass the FP16/BF16 safetensors check (NOT recommended)")
    ap.add_argument("--skip-pack", action="store_true")
    ap.add_argument("--skip-weight-err", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-upload", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse existing .arc if present")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--cleanup", action="store_true", help="delete downloaded HF model after packing")
    ap.add_argument("--stream-shards", action="store_true",
                    help="fetch safetensors shards from HF on demand and delete each after packing "
                         "(for huge checkpoints like Qwen4-35B-A3B; skips local weight-error check)")
    ap.add_argument("--keep-model", action="store_true")
    args = ap.parse_args()
    args.workdir = args.work_dir or default_workdir()
    log(f"[config] workdir={args.workdir} models={args.model}")
    reports = []
    for m in args.model:
        reports.append(process_model(m, args))
    log("\n===== SUMMARY =====")
    for r in reports:
        ev = r.get("eval", {})
        gen = [c.get("decode_tok_s") for c in ev.get("gen", []) if c.get("decode_tok_s")]
        log(f"{r['model_id']}: size={r['file_bytes']/2**20:.1f}MiB "
            f"werr={r.get('weight_err_pct')} ppl={ev.get('ppl')} tok/s={gen[-1] if gen else None} "
            f"uploaded={r.get('uploaded')}")


if __name__ == "__main__":
    main()
