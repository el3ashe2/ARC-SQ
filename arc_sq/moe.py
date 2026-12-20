"""ARC v4-MoE: ضغط نموذج MoE (Qwen1.5-MoE-A2.7B-Chat) بـ ARC v4 (16-bit: 5+5+6).

الخطوات:
  1) حزم النموذج إلى .arc (streaming safetensors, compress_lm_head, quant_embed Q8,
     codes16, r_bits=6) مع:
       - ضغط مصفوفات الخبراء ثلاثية الأبعاد (gate_up_proj/down_proj) ARC v4
         لكل خبير على حدة بفهرسة (Layer_ID, Expert_ID).
       - ضغط تيارات الأكواد بـ Zstd (حد شانون).
  2) حساب Weight Err% (Linear + خبراء).
  3) تحميل ARC fused + حساب PPL + tok/s + VRAM/RAM.
  4) حفظ report_moe_v4.json.
"""
import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from . import format as arc_format
from .format import load_arc_fused, save_arc_streaming
from .fast import build_dir_table

Q1 = "What is the capital of Egypt and name two famous landmarks there?"
Q2 = "Write a Python one-liner to check if a string is a palindrome."
Q3 = "Explain in two sentences why the sky is blue."
PROMPTS = [("Q1", Q1), ("Q2", Q2), ("Q3", Q3)]

EVAL_TOKENS = 4096
WINDOW = 512


def mib(b):
    return b / (1 << 20)


def load_eval_text():
    p = Path(__file__).with_name("wikitext2_test.txt")
    if p.exists():
        return p.read_text(encoding="utf-8")
    p2 = Path("/home/pc/arc_test/wikitext2_test.txt")
    return p2.read_text(encoding="utf-8")


def calc_perplexity(model, eval_ids, device):
    nll = 0.0
    n_tok = 0
    with torch.no_grad():
        for wi, s in enumerate(range(0, eval_ids.numel(), WINDOW)):
            t0 = time.perf_counter()
            x = eval_ids[s:s + WINDOW].unsqueeze(0).to(device)
            logits = model(x).logits
            tgt = x[0, 1:]
            lg = logits[0, :-1]
            total = 0.0
            step = 32
            for c in range(0, WINDOW - 1, step):
                chunk = lg[c:c + step].float()
                total += float(F.cross_entropy(chunk, tgt[c:c + step], reduction="sum").item())
            loss = total / (WINDOW - 1)
            nll += loss * x.numel()
            n_tok += x.numel()
            print(f"    ppl window {wi + 1}: loss {loss:.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)
            del logits, lg
    return float(np.exp(nll / n_tok))


def ask(model, tokenizer, prompt, device, max_new_tokens=80):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    dt = time.perf_counter() - t0
    new_ids = out[0][inputs.input_ids.shape[1]:]
    n_new = int(new_ids.numel())
    toks = n_new / dt if dt > 0 else 0.0
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), toks, dt, n_new


def _build_safetensors_loader(model_dir):
    import glob
    from safetensors import safe_open

    files = sorted(glob.glob(model_dir + "/*.safetensors"))
    idx_path = model_dir + "/model.safetensors.index.json"
    tensor_to_shard = {}
    if Path(idx_path).exists():
        wmap = json.loads(Path(idx_path).read_text())["weight_map"]
        for k, fn in wmap.items():
            tensor_to_shard[k] = model_dir + "/" + fn
    else:
        for fn in files:
            with safe_open(fn, framework="pt", device="cpu") as f:
                for k in f.keys():
                    tensor_to_shard[k] = fn
    handles = {}

    def get(key):
        fn = tensor_to_shard.get(key)
        if fn is None:
            return None
        h = handles.get(fn)
        if h is None:
            h = safe_open(fn, framework="pt", device="cpu")
            handles[fn] = h
        return h.get_tensor(key)

    return get


def weight_err(model_dir, arc_path, hdr, device):
    """Weight Err% للطبقات الخطية + مصفوفات الخبراء المضغوطة (بعد فك Zstd)."""
    with open(arc_path, "rb") as f:
        f.read(8)
        (hlen,) = struct.unpack("<Q", f.read(8))
        json.loads(f.read(hlen).decode("utf-8"))
        payload_start = f.tell()
        gpu_comp, cpu_comp, _bias = arc_format._load_comp_streams(f, payload_start, hdr, device)

    unpacker = arc_format.make_unpacker(arc_format.DIR_TABLE, device=device)
    unpacker.r_bits = int(hdr.get("arc_params", {}).get("r_bits", 6))
    unpacker.inv_r = 1.0 / float((1 << unpacker.r_bits) - 1)

    get = _build_safetensors_loader(model_dir)
    sq_lin_err = sq_lin_orig = 0.0
    sq_exp_err = sq_exp_orig = 0.0
    CHUNK_ELEMS = 32 * 1024 * 1024
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 1) الطبقات الخطية (streams على GPU)
    for layer in hdr["layers"]:
        name = layer["name"]
        key = name + ".weight"
        w_cpu = get(key)
        if w_cpu is None and name == "lm_head":
            for alt in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                w_cpu = get(alt)
                if w_cpu is not None:
                    break
        if w_cpu is None:
            raise KeyError(f"Weight missing from safetensors: {key}")
        out_dim, in_dim = layer["shape"]
        s_off, s_size = layer["stream_off"], layer["stream_size"]
        r_off, r_size = layer["rmax_off"], layer["rmax_size"]
        stream_t = gpu_comp[s_off:s_off + s_size]
        rmax_t = gpu_comp[r_off:r_off + r_size].view(torch.float32)
        rows_chunk = max(1, min(out_dim, CHUNK_ELEMS // in_dim))
        rec16 = torch.empty((rows_chunk, in_dim), dtype=torch.float16, device=device)
        for o0 in range(0, out_dim, rows_chunk):
            rows = min(rows_chunk, out_dim - o0)
            out_view = rec16[:rows]
            unpacker.unpack_into_f16_tile(stream_t, rmax_t, out_view, out_dim, o0,
                                          code_bits=int(layer.get("code_bits", 15)))
            w_orig = w_cpu[o0:o0 + rows].float().to(device)
            rec = out_view.float()
            sq_lin_err += float(((w_orig - rec) ** 2).sum().item())
            sq_lin_orig += float((w_orig ** 2).sum().item())
            del w_orig, rec
        del rec16
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"  linear weights done: err {math.sqrt(sq_lin_err / max(sq_lin_orig, 1e-30)) * 100:.3f}%", flush=True)

    # 2) مصفوفات الخبراء (streams على CPU → فك trên GPU لكل خبير)
    expert_entries = hdr.get("expert_params") or {}
    for pi, (pname, meta) in enumerate(expert_entries.items()):
        E = int(meta["num_experts"])
        out_dim, in_dim = int(meta["out_dim"]), int(meta["in_dim"])
        proj = meta.get("proj", "generic")
        if proj == "gate_up" and pname.endswith("gate_up_proj"):
            prefix = pname[:-len("gate_up_proj")]
        elif proj == "down" and pname.endswith("down_proj"):
            prefix = pname[:-len("down_proj")]
        else:
            prefix = None
        rec = torch.empty((out_dim, in_dim), dtype=torch.float16, device=device)
        sbuf = torch.zeros(max(int(m["stream_size"]) for m in meta["experts"]) + 16,
                           dtype=torch.uint8, device=device)
        for em in meta["experts"]:
            ei = int(em["expert_id"])
            s_off, s_size = int(em["stream_off"]), int(em["stream_size"])
            r_off, r_size = int(em["rmax_off"]), int(em["rmax_size"])
            sb = sbuf[:s_size]
            sb.copy_(cpu_comp[s_off:s_off + s_size])
            rb = cpu_comp[r_off:r_off + r_size].view(torch.float32).to(device)
            out_view = rec
            unpacker.unpack_into_f16_tile(sb, rb, out_view, out_dim, 0,
                                          code_bits=int(em.get("code_bits", 16)))
            if proj == "gate_up" and prefix is not None:
                g = get(f"{prefix}{ei}.gate_proj.weight")
                u = get(f"{prefix}{ei}.up_proj.weight")
                w_orig = torch.cat([g, u], dim=0).to(device=device, dtype=torch.float32)
            elif proj == "down" and prefix is not None:
                d = get(f"{prefix}{ei}.down_proj.weight")
                w_orig = d.to(device=device, dtype=torch.float32)
            else:
                full = get(pname)
                w_orig = full[ei].to(device=device, dtype=torch.float32)
            recf = out_view.float()
            sq_exp_err += float(((w_orig - recf) ** 2).sum().item())
            sq_exp_orig += float((w_orig ** 2).sum().item())
            del w_orig, recf
        print(f"  experts {pi + 1}/{len(expert_entries)} {pname.split('.')[-1]}: "
              f"err {math.sqrt(sq_exp_err / max(sq_exp_orig, 1e-30)) * 100:.3f}%", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    total = math.sqrt((sq_lin_err + sq_exp_err) / max(sq_lin_orig + sq_exp_orig, 1e-30)) * 100.0
    return {
        "total": float(total),
        "linear": float(math.sqrt(sq_lin_err / max(sq_lin_orig, 1e-30)) * 100.0),
        "expert": float(math.sqrt(sq_exp_err / max(sq_exp_orig, 1e-30)) * 100.0)
        if sq_exp_orig > 0 else 0.0,
    }


def ram_mib():
    return psutil.Process().memory_info().rss / (1 << 20)


def vram_mib(device):
    if device.type != "cuda":
        return 0.0
    free_m, total_m = torch.cuda.mem_get_info(device)
    return (total_m - free_m) / (1 << 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arc", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--r-bits", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--eval-tokens", type=int, default=4096)
    ap.add_argument("--skip-pack", action="store_true")
    ap.add_argument("--force-pack", action="store_true")
    ap.add_argument("--no-zstd", action="store_true")
    ap.add_argument("--zstd-level", type=int, default=3)
    ap.add_argument("--no-experts", action="store_true")
    ap.add_argument("--skip-orig", action="store_true")
    ap.add_argument("--skip-arc", action="store_true")
    ap.add_argument("--skip-ask", action="store_true")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    global EVAL_TOKENS
    EVAL_TOKENS = args.eval_tokens

    device = torch.device(args.device)
    try:
        if device.type == "cuda":
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(device)
            _ = torch.zeros(1, device=device)
    except Exception as e:
        print("CUDA unavailable, falling back to CPU:", e)
        device = torch.device("cpu")

    model_dir = args.model
    arc_path = args.arc
    res = {}
    print(f"torch {torch.__version__} | device {device}", flush=True)

    # 1) pack
    if not args.skip_pack and (args.force_pack or not Path(arc_path).exists()):
        print("\n=== Packing to .arc (streaming, v4 MoE + expert 3D ARC + Zstd) ===", flush=True)
        st = save_arc_streaming(
            model_dir, arc_path, with_tokenizer=True, verbose=True,
            compress_lm_head=True, quant_embed=True, codes16=True, r_bits=args.r_bits,
            compress_experts=not args.no_experts,
            zstd_compress=not args.no_zstd, zstd_level=args.zstd_level,
        )
        res["pack"] = st

    # header
    with open(arc_path, "rb") as f:
        f.read(8)
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    file_bytes = Path(arc_path).stat().st_size
    compressed_bytes = int(hdr["compressed_bytes"])
    expert_compressed_bytes = int(hdr.get("expert_compressed_bytes", 0))
    raw_stream_bytes = compressed_bytes + expert_compressed_bytes
    zstd_size = int(hdr.get("zstd_size", 0))
    file_before_zstd = 16 + hlen + int(hdr["payload_bytes"])

    n_lin_w = sum(int(l["n"]) for l in hdr["layers"])
    expert_entries = hdr.get("expert_params") or {}
    n_exp_w = 0
    for meta in expert_entries.values():
        E, out_d, in_d = (int(v) for v in meta["shape"])
        n_exp_w += E * out_d * in_d
    n_total_w = n_lin_w + n_exp_w

    res["file_bytes"] = file_bytes
    res["file_bytes_before_zstd"] = file_before_zstd
    res["zstd_savings_pct"] = float((1.0 - file_bytes / file_before_zstd) * 100.0) if file_before_zstd else 0.0
    res["zstd"] = bool(hdr.get("zstd", False))
    res["zstd_level"] = int(hdr.get("zstd_level", 0))
    res["zstd_size"] = zstd_size
    res["zstd_mib"] = mib(zstd_size)
    res["compressed_bytes"] = compressed_bytes
    res["expert_compressed_bytes"] = expert_compressed_bytes
    res["raw_stream_bytes"] = raw_stream_bytes
    res["payload_bytes"] = int(hdr["payload_bytes"])
    res["n_layers"] = len(hdr["layers"])
    res["n_expert_params"] = len(expert_entries)
    res["n_expert_matrices"] = int(sum(len(m["experts"]) for m in expert_entries.values()))
    res["n_linear_weights"] = n_lin_w
    res["n_expert_weights"] = n_exp_w
    res["n_compressed_weights"] = n_total_w
    res["bits_per_weight"] = raw_stream_bytes * 8.0 / n_total_w
    res["zstd_bits_per_weight"] = (zstd_size * 8.0 / n_total_w) if zstd_size else 0.0
    res["packed_mib"] = mib(raw_stream_bytes)
    res["packed_mib_no_experts"] = mib(compressed_bytes)
    res["r_bits"] = int(hdr.get("arc_params", {}).get("r_bits", args.r_bits))
    print(
        f"ARC file: {file_bytes / 2**20:.2f} MiB (before zstd {file_before_zstd / 2**20:.2f} MiB, "
        f"-{res['zstd_savings_pct']:.1f}%) | raw streams {res['packed_mib']:.2f} MiB "
        f"(linear {mib(compressed_bytes):.2f} + experts {mib(expert_compressed_bytes):.2f}) | "
        f"layers {res['n_layers']} + expert params {res['n_expert_params']} "
        f"({res['n_expert_matrices']} matrices) | weights {n_total_w / 1e6:.2f}M | "
        f"bits/w {res['bits_per_weight']:.3f} | zstd bits/w {res['zstd_bits_per_weight']:.3f}",
        flush=True,
    )

    # 2) weight err
    print("\n=== Weight reconstruction error ===", flush=True)
    t0 = time.perf_counter()
    we = weight_err(model_dir, arc_path, hdr,
                    torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    res["weight_err_pct"] = we["total"]
    res["weight_err_linear_pct"] = we["linear"]
    res["weight_err_expert_pct"] = we["expert"]
    res["weight_err_time_s"] = time.perf_counter() - t0
    print(f"Weight Err% = {we['total']:.2f}% (linear {we['linear']:.2f}%, experts {we['expert']:.2f}%) "
          f"({res['weight_err_time_s']:.1f}s)", flush=True)

    # eval text
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    text = load_eval_text()
    all_ids = tokenizer(text[:80000], return_tensors="pt").input_ids[0]
    n_use = min(EVAL_TOKENS, (all_ids.numel() // WINDOW) * WINDOW)
    eval_ids = all_ids[:n_use]
    n_windows = n_use // WINDOW
    print(f"PPL text: WikiText-2 test, {n_use} tokens, {n_windows} windows of {WINDOW}", flush=True)

    # 3) ARC model
    if not args.skip_arc:
        print("\n=== ARC model (load_arc_fused, experts decoded on demand) ===", flush=True)
        t0 = time.perf_counter()
        try:
            model_arc, tok_arc, stats = load_arc_fused(arc_path, device=device, with_tokenizer=True,
                                                       verbose=True, return_stats=True)
        except Exception as e:
            print("GPU load failed, falling back to CPU:", e)
            device = torch.device("cpu")
            model_arc, tok_arc, stats = load_arc_fused(arc_path, device=device, with_tokenizer=True,
                                                       verbose=True, return_stats=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_ready = time.perf_counter() - t0
        res["arc_ready_s"] = t_ready
        res["arc_stats"] = stats
        res["arc_vram_mib"] = vram_mib(device)
        res["arc_ram_mib"] = ram_mib()
        print(f"ready in {t_ready:.3f}s | VRAM ~{res['arc_vram_mib']:.0f} MiB | RAM ~{res['arc_ram_mib']:.0f} MiB",
              flush=True)

        t0 = time.perf_counter()
        res["ppl_arc"] = calc_perplexity(model_arc, eval_ids, device)
        res["ppl_arc_s"] = time.perf_counter() - t0
        res["ppl_eval_tokens"] = int(n_use)
        res["arc_vram_after_ppl_mib"] = vram_mib(device)
        res["arc_ram_after_ppl_mib"] = ram_mib()
        print(f"PPL arc = {res['ppl_arc']:.3f} ({res['ppl_arc_s']:.1f}s) | "
              f"VRAM ~{res['arc_vram_after_ppl_mib']:.0f} MiB | RAM ~{res['arc_ram_after_ppl_mib']:.0f} MiB",
              flush=True)

        if not args.skip_ask:
            res["ans_arc"] = {}
            res["toks_arc"] = {}
            for tag, p in PROMPTS:
                ans, toks, dt, n = ask(model_arc, tok_arc, p, device, args.max_new)
                res["ans_arc"][tag] = ans
                res["toks_arc"][tag] = {"tok_s": toks, "n_new": n, "time_s": dt}
                print(f"  [{tag}] ({toks:.2f} tok/s, {dt:.1f}s) {ans[:200]!r}", flush=True)
        del model_arc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # summary
    print("\n" + "=" * 110)
    print(f"{'Method':<22} | {'Weight Err%':<11} | {'PPL':<9} | {'File MiB':<11} | {'Bits/w (raw)':<12} | {'Bits/w (zstd)':<13}")
    print("-" * 110)
    if "ppl_arc" in res:
        print(f"{'ARC v4-MoE + zstd':<22} | {res['weight_err_pct']:<10.2f}% | {res['ppl_arc']:<9.3f} | "
              f"{res['file_bytes'] / 2**20:>8.2f} MiB | {res['bits_per_weight']:<12.3f} | {res['zstd_bits_per_weight']:<13.3f}")
    print("=" * 110)

    if args.report:
        Path(args.report).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved report: {args.report}")


if __name__ == "__main__":
    main()
