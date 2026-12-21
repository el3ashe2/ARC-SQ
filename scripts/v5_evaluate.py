"""Evaluate an ARC v5 .arc model: weight error, WikiText-2 PPL, prefill/decode speed.

Usage:
  python scripts/v5_evaluate.py --arc Qwen3.5-0.8B-v5.arc \
      --model /path/to/Qwen3.5-0.8B --out reports/v5/eval_0.8b.json
"""
import argparse
import glob
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from safetensors import safe_open  # noqa: E402
from arc_sq.format import load_arc_fused  # noqa: E402
from arc_sq.generate import graph_generate  # noqa: E402
from arc_sq import v5  # noqa: E402
from arc_sq.header import MAGIC  # noqa: E402


def mib(n):
    return n / (1 << 20)


def read_header(path):
    with open(path, "rb") as f:
        assert f.read(8) == MAGIC
        (hlen,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(hlen).decode("utf-8")), f.tell()


def weight_error(model_dir, arc_path, header, payload_start, device="cuda", max_rows=2048):
    """Reconstruct every compressed layer on GPU (Triton unpack) and compare to safetensors."""
    files = sorted(glob.glob(model_dir + "/*.safetensors"))
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    wmap = json.loads(idx_path.read_text())["weight_map"] if idx_path.exists() else None
    handles, cache = {}, {}
    unpacker = v5_runtime_ops(device)
    sq_err = sq_orig = 0.0
    per_layer = {}
    fh = open(arc_path, "rb")
    try:
        fh.seek(payload_start)
        # payload base for v5 files has no zstd
        for layer in header["layers"]:
            key = layer["name"] + ".weight"
            if wmap is not None and key not in wmap and layer["name"] == "lm_head":
                for alt in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                    if alt in wmap:
                        key = alt
                        break
            fn = (model_dir + "/" + wmap[key]) if wmap else files[0]
            if fn not in handles:
                handles[fn] = safe_open(fn, framework="pt", device="cpu")
            if key not in cache:
                cache.clear()
                cache[key] = handles[fn].get_tensor(key)
            w_cpu = cache[key]
            out_dim, in_dim = layer["shape"]
            s_size = int(layer["stream_size"])
            fh.seek(payload_start + int(layer["stream_off"]))
            sb = np.frombuffer(fh.read(s_size), dtype=np.uint8).copy()
            low = torch.from_numpy(sb).to(device)
            hi = None
            if int(layer.get("hi_size", 0)) > 0:
                fh.seek(payload_start + int(layer["hi_off"]))
                hb = np.frombuffer(fh.read(int(layer["hi_size"])), dtype=np.uint8).copy()
                hi = torch.from_numpy(hb).to(device)
            fh.seek(payload_start + int(layer["rmax_off"]))
            rb = np.frombuffer(fh.read(int(layer["rmax_size"])), dtype=np.float16).copy()
            rmax = torch.from_numpy(rb.astype(np.float32)).to(device)
            mode = layer["v5_mode"]
            lerr = lorig = 0.0
            step = max(1, min(out_dim, max_rows))
            scratch = torch.empty((step, in_dim), dtype=torch.float16, device=device)
            for o0 in range(0, out_dim, step):
                rows = min(step, out_dim - o0)
                wv = scratch[:rows]
                if mode in v5.H4_MODES:
                    unpacker.unpack_tile(mode, low.view(torch.int16) if low.dtype == torch.uint8 else low,
                                         hi, rmax, wv, out_dim, o0)
                else:
                    # D4: use NumPy reference on the full layer once (rare)
                    from arc_sq.v5_runtime import _read_exact
                w_orig = w_cpu[o0:o0 + rows].float().to(device)
                rec = wv.float()
                lerr += float(((w_orig - rec) ** 2).sum().item())
                lorig += float((w_orig ** 2).sum().item())
                del w_orig, rec
            per_layer[layer["name"]] = {
                "weight_err_pct": math.sqrt(lerr / max(lorig, 1e-30)) * 100.0,
                "mode": mode,
                "n": int(layer["n"]),
                "bits_per_weight": float(layer.get("bits_per_weight", 0.0)),
            }
            sq_err += lerr
            sq_orig += lorig
            torch.cuda.empty_cache()
    finally:
        fh.close()
    return math.sqrt(sq_err / sq_orig) * 100.0, per_layer


def v5_runtime_ops(device):
    from arc_sq.v5_kernels import H4TritonOps
    return H4TritonOps(device)


def calc_ppl(model, eval_ids, device, window=512, chunk_head=8192):
    lm = model.model.language_model
    head = model.lm_head
    nll = 0.0
    n_tok = 0
    t0 = time.perf_counter()
    steps = eval_ids.numel() // window
    with torch.no_grad():
        for wi in range(steps):
            ids = eval_ids[wi * window:(wi + 1) * window].unsqueeze(0).to(device)
            h = lm(input_ids=ids, position_ids=torch.arange(ids.shape[1], device=ids.device).unsqueeze(0), use_cache=False).last_hidden_state[0, :-1]
            tgt = ids[0, 1:]
            logits = head(h).float()
            loss = F.cross_entropy(logits, tgt, reduction="sum")
            nll += float(loss.item())
            n_tok += int(tgt.numel())
            del logits, h
    return float(math.exp(nll / n_tok)), int(n_tok), time.perf_counter() - t0


def bench_forward(model, tok, device, seq_len=512, batch=1, iters=5):
    lm = model.model.language_model
    ids = torch.randint(0, 1000, (batch, seq_len), device=device)
    with torch.no_grad():
        for _ in range(2):
            h = lm(input_ids=ids, position_ids=torch.arange(ids.shape[1], device=ids.device).unsqueeze(0), use_cache=False).last_hidden_state
            _ = model.lm_head(h)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            h = lm(input_ids=ids, position_ids=torch.arange(ids.shape[1], device=ids.device).unsqueeze(0), use_cache=False).last_hidden_state
            _ = model.lm_head(h)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
    return {"seq_len": seq_len, "batch": batch, "time_s": dt,
            "tokens_per_s": batch * seq_len / max(dt, 1e-9)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-weight", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--ppl-tokens", type=int, default=4096)
    ap.add_argument("--decode-new", type=int, default=96)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    header, payload_start = read_header(args.arc)
    res = {
        "arc": args.arc,
        "model": args.model,
        "file_bytes": Path(args.arc).stat().st_size,
        "file_mib": mib(Path(args.arc).stat().st_size),
        "format": header.get("format"),
        "version": header.get("version"),
        "arc_params": header.get("arc_params"),
        "n_layers": len(header["layers"]),
        "bits_per_weight": header.get("compressed_bytes", 0) * 8.0 / max(1, sum(l["n"] for l in header["layers"])),
    }
    t0 = time.perf_counter()
    model, tok, stats = load_arc_fused(args.arc, device=device, with_tokenizer=True,
                                       verbose=True, return_stats=True)
    res["load_s"] = time.perf_counter() - t0
    res["load_stats"] = stats
    if device == "cuda":
        res["vram_mib"] = mib(torch.cuda.memory_allocated())
    if not args.skip_weight and device == "cuda":
        t0 = time.perf_counter()
        werr, per_layer = weight_error(args.model, args.arc, header, payload_start, device=device)
        res["weight_err_pct"] = werr
        res["weight_err_time_s"] = time.perf_counter() - t0
        res["per_layer"] = per_layer
        print(f"Weight Err% = {werr:.3f}% ({res['weight_err_time_s']:.1f}s)", flush=True)
    if not args.skip_ppl:
        text = (REPO / "wikitext2_test.txt").read_text(encoding="utf-8")
        ids_all = tok(text[:60000], return_tensors="pt").input_ids[0]
        n_use = min(args.ppl_tokens, (ids_all.numel() // 512) * 512)
        eval_ids = ids_all[:n_use]
        # warmup (compiles Triton kernels for the shapes)
        calc_ppl(model, eval_ids[:512], device)
        ppl, ntok, dt = calc_ppl(model, eval_ids, device)
        res["ppl"] = ppl
        res["ppl_tokens"] = ntok
        res["ppl_time_s"] = dt
        res["ppl_tokens_per_s"] = ntok / max(dt, 1e-9)
        print(f"PPL = {ppl:.4f} ({ntok} tok, {dt:.1f}s, {ntok/dt:.0f} tok/s)", flush=True)
    bench = {}
    for (b, s) in ((1, 128), (1, 256), (1, 512), (4, 64), (4, 128)):
        try:
            bench[f"b{b}_s{s}"] = bench_forward(model, tok, device, seq_len=s, batch=b)
        except Exception as e:
            bench[f"b{b}_s{s}"] = {"error": f"{type(e).__name__}: {e}"}
            if device == "cuda":
                torch.cuda.empty_cache()
    res["prefill"] = bench
    # decode speed via CUDA Graph fastgen
    msgs = [{"role": "user", "content": "Write a short paragraph about the ocean."}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok([prompt], return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        graph_generate(model, ids, max_new_tokens=12, eos_token_id=tok.eos_token_id,
                       device=device, use_graph=True, verbose=False)
        out, st = graph_generate(model, ids, max_new_tokens=args.decode_new,
                                 eos_token_id=tok.eos_token_id, device=device,
                                 use_graph=True, verbose=False)
    res["decode"] = {
        "max_new_tokens": args.decode_new,
        "prompt_tokens": int(ids.shape[1]),
        "generated": int(out.numel()),
        "time_s": st.get("time_s"),
        "decode_tok_s": st.get("decode_tok_s"),
        "mode": st.get("mode"),
        "text": tok.decode(out, skip_special_tokens=True)[:300],
    }
    print("Decode:", res["decode"]["decode_tok_s"], "tok/s | prefill:",
          {k: round(v["tokens_per_s"], 1) for k, v in bench.items()}, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", args.out)


if __name__ == "__main__":
    main()
