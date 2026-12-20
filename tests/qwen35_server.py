"""اختبار ضغط arc_t5r5 على Qwen3.5 على السيرفر (GPU) — الأصل مقابل ARC مقابل Ollama.

الخطوات:
  1) حزم النموذج إلى ملف .arc (إن لم يكن موجوداً) عبر save_arc_streaming.
  2) حساب خطأ إعادة بناء الأوزان (Weight Err%) بمقارنة كل طبقة Linear بالأصل.
  3) تحميل النموذج الأصلي fp16 على GPU وحساب PPL (WikiText-2) والأجوبة.
  4) تحميل النموذج المضغوط بـ load_arc_fused وحساب PPL والأجوبة + VRAM.
  5) (اختياري) استدعاء نفس الأسئلة من Ollama على نفس السيرفر للمقارنة.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

# allow running from a source checkout without `pip install -e .`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from arc_sq import format as arc_format
from arc_sq.format import load_arc_fused, save_arc_streaming
from arc_sq.torch_gpu import TorchArcUnpacker
from arc_sq.fast import build_dir_table
from arc_sq.fast_gpu import numba_cuda_ok

from transformers import AutoTokenizer, AutoConfig
import transformers

EVAL_TOKENS = 4096
WINDOW = 512

Q1 = "What is the capital of Egypt and name two famous landmarks there?"
Q2 = "Write a Python one-liner to check if a string is a palindrome."
Q3 = "Explain in two sentences why the sky is blue."
PROMPTS = [("Q1", Q1), ("Q2", Q2), ("Q3", Q3)]


def mib(b):
    return b / (1 << 20)


def load_eval_text():
    return Path(__file__).with_name("wikitext2_test.txt").read_text(encoding="utf-8")


def calc_perplexity(model, eval_ids, device):
    nll = 0.0
    n_tok = 0
    with torch.no_grad():
        for s in range(0, eval_ids.numel(), WINDOW):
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
            del logits, lg
    return float(np.exp(nll / n_tok))


def ask(model, tokenizer, prompt, device, max_new_tokens=80):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def ask_ollama(model_name, prompt, max_new_tokens=80, url="http://127.0.0.1:11434/api/generate"):
    body = json.dumps({
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": max_new_tokens},
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    return d.get("response", "").strip()


def model_class_for(cfg):
    arch = (getattr(cfg, "architectures", None) or [None])[0]
    if arch:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls
    return transformers.AutoModelForImageTextToText


def calc_perplexity_offload(model, eval_ids, device, lm_head_w, chunk=32):
    """PPL مع إبقاء embed_tokens و lm_head على CPU (لنموذج 9B على GPU 8GB)."""
    lm = model.model.language_model
    embed = lm.embed_tokens
    nll = 0.0
    n_tok = 0
    with torch.no_grad():
        for s in range(0, eval_ids.numel(), WINDOW):
            ids = eval_ids[s:s + WINDOW].unsqueeze(0)
            h = embed(ids).to(device)
            out = lm(inputs_embeds=h, use_cache=False)
            hlast = out.last_hidden_state[0].float().cpu()
            tgt = ids[0, 1:]
            total = 0.0
            for c in range(0, WINDOW - 1, chunk):
                n = min(chunk, WINDOW - 1 - c)
                logits = F.linear(hlast[c:c + n], lm_head_w)
                total += float(F.cross_entropy(logits, tgt[c:c + n], reduction="sum").item())
            loss = total / (WINDOW - 1)
            nll += loss * ids.numel()
            n_tok += ids.numel()
            del h, out, hlast
    return float(np.exp(nll / n_tok))


def ask_offload(model, tokenizer, prompt, device, lm_head_w, max_new_tokens=80):
    from transformers.cache_utils import DynamicCache

    lm = model.model.language_model
    embed = lm.embed_tokens
    eos = tokenizer.eos_token_id
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer([text], return_tensors="pt").input_ids
    with torch.no_grad():
        cache = DynamicCache(config=lm.config)
        h = embed(ids).to(device)
        out = lm(inputs_embeds=h, past_key_values=cache, use_cache=True)
        nxt = F.linear(out.last_hidden_state[:, -1].float().cpu(), lm_head_w).argmax(-1, keepdim=True)
        gen = [nxt.item()]
        for _ in range(max_new_tokens - 1):
            if nxt.item() == eos:
                break
            h = embed(nxt).to(device)
            out = lm(inputs_embeds=h, past_key_values=cache, use_cache=True)
            nxt = F.linear(out.last_hidden_state[:, -1].float().cpu(), lm_head_w).argmax(-1, keepdim=True)
            gen.append(nxt.item())
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def calc_perplexity_chunked(model, eval_ids, device, chunk_vocab=8192):
    """PPL مع lm_head مضغوط (ChunkedArcLinear): يحسب logsumexp على شرائح بدون تخزين logits كاملة."""
    lm = model.model.language_model
    head = model.lm_head
    nll = 0.0
    n_tok = 0
    with torch.no_grad():
        for s in range(0, eval_ids.numel(), WINDOW):
            ids = eval_ids[s:s + WINDOW].unsqueeze(0).to(device)
            h = lm(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]  # (W-1, hidden) fp16
            tgt = ids[0, 1:]
            lse = torch.full((WINDOW - 1,), float("-inf"), device=device, dtype=torch.float32)
            tgt_logit = torch.zeros(WINDOW - 1, device=device, dtype=torch.float32)
            for o0 in range(0, head.out_dim, chunk_vocab):
                o1 = min(o0 + chunk_vocab, head.out_dim)
                w = head.ops.get_scratch(o1 - o0, head.in_dim)
                head.ops.unpacker.unpack_into_f16_tile(head.stream, head.r_max, w, head.out_dim, o0, code_bits=int(getattr(head, 'code_bits', 15)))
                lg = F.linear(h, w).float()  # (W-1, chunk) fp32
                lse = torch.logaddexp(lse, torch.logsumexp(lg, dim=-1))
                m = (tgt >= o0) & (tgt < o1)
                if m.any():
                    idx = torch.nonzero(m, as_tuple=False).squeeze(1)
                    tgt_logit[idx] = lg[idx, tgt[idx] - o0]
            loss = float((lse - tgt_logit).mean().item())
            nll += loss * ids.numel()
            n_tok += ids.numel()
    return float(np.exp(nll / n_tok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arc", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-pack", action="store_true")
    ap.add_argument("--skip-orig", action="store_true")
    ap.add_argument("--skip-arc", action="store_true")
    ap.add_argument("--skip-ollama", action="store_true")
    ap.add_argument("--ollama-model", default="qwen3.5:0.8b")
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--offload-nonlinear", action="store_true",
                    help="إبقاء embed_tokens و lm_head على CPU (لـ 9B على GPU 8GB)")
    ap.add_argument("--embed-cpu", action="store_true",
                    help="إبقاء Q8Embedding على CPU (توفير ~1GB VRAM لـ 9B v2)")
    ap.add_argument("--compress-lm-head", action="store_true",
                    help="ضغط lm_head بـ arc_t5r5 عند الحزم")
    ap.add_argument("--quant-embed", action="store_true",
                    help="ضغط embed_tokens بصيغة Q8 عند الحزم")
    ap.add_argument("--report", default=None, help="حفظ النتائج JSON")
    args = ap.parse_args()

    device = torch.device(args.device)
    model_dir = args.model
    arc_path = args.arc
    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | numba_cuda={numba_cuda_ok()}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
    res = {}

    # ---------- 1) الحزم ----------
    if not args.skip_pack and not Path(arc_path).exists():
        print("\n=== Packing to .arc (streaming) ===", flush=True)
        st = save_arc_streaming(
            model_dir, arc_path, with_tokenizer=True, verbose=True,
            compress_lm_head=args.compress_lm_head, quant_embed=args.quant_embed,
        )
        res["pack"] = st
    hdr = None
    with open(arc_path, "rb") as f:
        import struct
        f.read(8)
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    res["file_bytes"] = Path(arc_path).stat().st_size
    res["compressed_bytes"] = hdr["compressed_bytes"]
    res["payload_bytes"] = hdr["payload_bytes"]
    res["n_layers"] = len(hdr["layers"])
    n_lin_w = sum(l["n"] for l in hdr["layers"])
    res["n_linear_weights"] = n_lin_w
    res["bits_per_weight"] = hdr["compressed_bytes"] * 8.0 / n_lin_w
    res["ratio_fp32"] = (n_lin_w * 4.0) / hdr["compressed_bytes"]
    res["ratio_fp16"] = (n_lin_w * 2.0) / hdr["compressed_bytes"]
    res["packed_mib"] = mib(hdr["compressed_bytes"])
    print(f"ARC file: {res['file_bytes']/2**20:.2f} MiB | compressed linear {res['packed_mib']:.2f} MiB | "
          f"layers {res['n_layers']} | weights {n_lin_w/1e6:.2f}M | bits/w {res['bits_per_weight']:.3f} | "
          f"ratio fp32 {res['ratio_fp32']:.2f}x fp16 {res['ratio_fp16']:.2f}x")

    # ---------- 2) خطأ الوزن ----------
    print("\n=== Weight reconstruction error ===", flush=True)
    t0 = time.perf_counter()
    sq_err, sq_orig = 0.0, 0.0
    shard = model_dir + "/model.safetensors-00001-of-00001.safetensors"
    import glob
    files = sorted(glob.glob(model_dir + "/*.safetensors"))
    idx_path = model_dir + "/model.safetensors.index.json"
    if Path(idx_path).exists():
        wmap = json.loads(Path(idx_path).read_text())["weight_map"]
    else:
        wmap = None
    from safetensors import safe_open
    handles = {}
    w_cpu_cache = {}
    CHUNK_ELEMS = 32 * 1024 * 1024  # 64 MiB fp16 / 128 MiB fp32 per chunk
    torch.cuda.empty_cache()
    with open(arc_path, "rb") as f:
        f.read(8)
        (hlen,) = struct.unpack("<Q", f.read(8))
        f.read(hlen)
        payload_start = f.tell()
        unpacker = arc_format.make_unpacker(arc_format.DIR_TABLE, device=device)
        unpacker.r_bits = int(hdr.get("arc_params", {}).get("r_bits", 5))
        unpacker.inv_r = 1.0 / float((1 << unpacker.r_bits) - 1)
        for layer in hdr["layers"]:
            name = layer["name"]
            key = name + ".weight"
            if wmap and key not in wmap and name == "lm_head":
                for alt in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                    if alt in wmap:
                        key = alt
                        break
            fn = (model_dir + "/" + wmap[key]) if wmap else files[0]
            if fn not in handles:
                handles[fn] = safe_open(fn, framework="pt", device="cpu")
            if key not in w_cpu_cache:
                w_cpu_cache.clear()
                w_cpu_cache[key] = handles[fn].get_tensor(key)
            w_cpu = w_cpu_cache[key]
            out_dim, in_dim = layer["shape"]
            f.seek(payload_start + layer["stream_off"])
            stream = np.zeros(layer["stream_size"] + 128, dtype=np.uint8)
            stream[:layer["stream_size"]] = np.frombuffer(
                f.read(layer["stream_size"]), dtype=np.uint8
            )
            f.seek(payload_start + layer["rmax_off"])
            rmax = np.frombuffer(f.read(layer["rmax_size"]), dtype=np.float32).copy()
            stream_t = torch.from_numpy(stream).to(device)
            rmax_t = torch.from_numpy(rmax).to(device)
            rows_chunk = max(1, min(out_dim, CHUNK_ELEMS // in_dim))
            rec16 = torch.empty((rows_chunk, in_dim), dtype=torch.float16, device=device)
            for o0 in range(0, out_dim, rows_chunk):
                rows = min(rows_chunk, out_dim - o0)
                out_view = rec16[:rows]
                unpacker.unpack_into_f16_tile(stream_t, rmax_t, out_view, out_dim, o0, code_bits=int(layer.get('code_bits', 15)))
                w_orig = w_cpu[o0:o0 + rows].float().to(device)
                rec = out_view.float()
                sq_err += float(((w_orig - rec) ** 2).sum().item())
                sq_orig += float((w_orig ** 2).sum().item())
                del w_orig, rec
            del stream_t, rmax_t, rec16
            torch.cuda.empty_cache()
    res["weight_err_pct"] = float(np.sqrt(sq_err / sq_orig) * 100.0)
    res["weight_err_time_s"] = time.perf_counter() - t0
    print(f"Weight Err% = {res['weight_err_pct']:.2f}%  ({res['weight_err_time_s']:.1f}s)", flush=True)

    # ---------- بيانات التقييم ----------
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    text = load_eval_text()
    all_ids = tokenizer(text[:60000], return_tensors="pt").input_ids[0]
    n_use = min(EVAL_TOKENS, (all_ids.numel() // WINDOW) * WINDOW)
    eval_ids = all_ids[:n_use]
    n_windows = n_use // WINDOW
    print(f"PPL text: WikiText-2 test, {n_use} tokens, {n_windows} windows of {WINDOW}")

    # ---------- 3) الأصل ----------
    if not args.skip_orig:
        print("\n=== Original model (fp16) ===", flush=True)
        cfg = AutoConfig.from_pretrained(model_dir)
        cls = model_class_for(cfg)
        t0 = time.perf_counter()
        model_orig = cls.from_pretrained(model_dir, dtype=torch.float16).to(device).eval()
        torch.cuda.synchronize(device)
        t_load = time.perf_counter() - t0
        free_m, total_m = torch.cuda.mem_get_info(device)
        res["orig_load_s"] = t_load
        res["orig_vram_mib"] = mib(total_m - free_m)
        print(f"loaded in {t_load:.1f}s | VRAM used ~{res['orig_vram_mib']:.0f} MiB", flush=True)
        t0 = time.perf_counter()
        res["ppl_orig"] = calc_perplexity(model_orig, eval_ids, device)
        res["ppl_orig_s"] = time.perf_counter() - t0
        print(f"PPL orig = {res['ppl_orig']:.3f} ({res['ppl_orig_s']:.1f}s)", flush=True)
        res["ans_orig"] = {}
        for tag, p in PROMPTS:
            res["ans_orig"][tag] = ask(model_orig, tokenizer, p, device, args.max_new)
            print(f"  [{tag}] {res['ans_orig'][tag][:300]!r}", flush=True)
        del model_orig
        torch.cuda.empty_cache()

    # ---------- 4) ARC ----------
    if not args.skip_arc:
        print("\n=== ARC model (load_arc_fused) ===", flush=True)
        t0 = time.perf_counter()
        cpu_mods = None
        if args.offload_nonlinear:
            cpu_mods = ["model.language_model.embed_tokens", "lm_head"]
        elif args.embed_cpu:
            cpu_mods = ["model.language_model.embed_tokens"]
        model_arc, tok_arc, stats = load_arc_fused(
            arc_path, device=device, with_tokenizer=True, verbose=True, return_stats=True,
            cpu_modules=cpu_mods)
        torch.cuda.synchronize(device)
        t_ready = time.perf_counter() - t0
        free_m, total_m = torch.cuda.mem_get_info(device)
        res["arc_ready_s"] = t_ready
        res["arc_stats"] = stats
        res["arc_vram_mib"] = mib(total_m - free_m)
        print(f"ready in {t_ready:.3f}s | VRAM used ~{res['arc_vram_mib']:.0f} MiB", flush=True)
        if args.offload_nonlinear:
            # 9B: embed_tokens (2GB) + lm_head (2GB) على CPU بدل الـGPU
            model_arc.model.language_model.embed_tokens.to("cpu")
            model_arc.lm_head.to("cpu")
            lm_head_w = model_arc.lm_head.weight.detach().float().cpu()
            model_arc.lm_head = None
            free_m, total_m = torch.cuda.mem_get_info(device)
            res["arc_vram_mib_after_offload"] = mib(total_m - free_m)
            print(f"offload embed+lm_head to CPU | VRAM used now ~{res['arc_vram_mib_after_offload']:.0f} MiB", flush=True)
            t0 = time.perf_counter()
            res["ppl_arc"] = calc_perplexity_offload(model_arc, eval_ids, device, lm_head_w)
            res["ppl_arc_s"] = time.perf_counter() - t0
            print(f"PPL arc = {res['ppl_arc']:.3f} ({res['ppl_arc_s']:.1f}s)", flush=True)
            res["ans_arc"] = {}
            for tag, p in PROMPTS:
                res["ans_arc"][tag] = ask_offload(model_arc, tok_arc, p, device, lm_head_w, args.max_new)
                print(f"  [{tag}] {res['ans_arc'][tag][:300]!r}", flush=True)
        else:
            from arc_sq.torch_gpu import ChunkedArcLinear
            chunked_head = isinstance(model_arc.lm_head, ChunkedArcLinear)
            if chunked_head:
                # تسخين prefill/lm_head: نافذة واحدة غير محسوبة لترجمة نوى Triton (codes16) قبل القياس
                t_w = time.perf_counter()
                calc_perplexity_chunked(model_arc, eval_ids[:WINDOW], device)
                res["ppl_warmup_s"] = time.perf_counter() - t_w
                print(f"PPL warmup (1 window) = {res['ppl_warmup_s']:.2f}s", flush=True)
            t0 = time.perf_counter()
            if chunked_head:
                res["ppl_arc"] = calc_perplexity_chunked(model_arc, eval_ids, device)
            else:
                res["ppl_arc"] = calc_perplexity(model_arc, eval_ids, device)
            res["ppl_arc_s"] = time.perf_counter() - t0
            print(f"PPL arc = {res['ppl_arc']:.3f} ({res['ppl_arc_s']:.1f}s) [chunked_head={chunked_head}]", flush=True)
            res["ans_arc"] = {}
            for tag, p in PROMPTS:
                t0 = time.perf_counter()
                res["ans_arc"][tag] = ask(model_arc, tok_arc, p, device, args.max_new)
                print(f"  [{tag}] ({time.perf_counter()-t0:.1f}s) {res['ans_arc'][tag][:300]!r}", flush=True)
        del model_arc
        torch.cuda.empty_cache()

    # ---------- 5) Ollama ----------
    if not args.skip_ollama:
        print(f"\n=== Ollama reference ({args.ollama_model}) ===", flush=True)
        res["ans_ollama"] = {}
        for tag, p in PROMPTS:
            try:
                res["ans_ollama"][tag] = ask_ollama(args.ollama_model, p, args.max_new)
                print(f"  [{tag}] {res['ans_ollama'][tag][:300]!r}", flush=True)
            except Exception as e:
                print(f"  [{tag}] Ollama error: {e}")
                res["ans_ollama"][tag] = f"<error: {e}>"

    # ---------- التقرير ----------
    print("\n" + "=" * 100)
    print(f"{'Method':<20} | {'Weight Err%':<11} | {'PPL':<8} | {'Packed':<12} | {'Bits/w':<7} | {'Ratio':<6}")
    print("-" * 100)
    if "ppl_orig" in res:
        print(f"{'Original (FP16)':<20} | {'-':<11} | {res['ppl_orig']:<8.3f} | "
              f"{res['packed_mib']*4:>7.2f} MiB* | {'32.000':<7} | {'1.00x':<6}")
    if "ppl_arc" in res:
        print(f"{'arc_t5r5 (fused)':<20} | {res['weight_err_pct']:<10.2f}% | {res['ppl_arc']:<8.3f} | "
              f"{res['packed_mib']:>7.2f} MiB | {res['bits_per_weight']:<7.3f} | {res['ratio_fp32']:<5.2f}x")
    print("=" * 100)
    print("* Original packed column = equivalent fp32 linear weight bytes (32 bits/weight).")
    if "ppl_orig" in res and "ppl_arc" in res:
        print(f"PPL delta: {res['ppl_arc'] - res['ppl_orig']:+.3f} ({(res['ppl_arc']/res['ppl_orig']-1)*100:+.2f}%)")

    for tag, p in PROMPTS:
        print(f"\n[{tag}: {p}]")
        if "ans_orig" in res:
            print(f"  Orig   : {res['ans_orig'].get(tag)}")
        if "ans_arc" in res:
            print(f"  Arc    : {res['ans_arc'].get(tag)}")
        if "ans_ollama" in res:
            print(f"  Ollama : {res['ans_ollama'].get(tag)}")

    if args.report:
        Path(args.report).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved report: {args.report}")


if __name__ == "__main__":
    main()
