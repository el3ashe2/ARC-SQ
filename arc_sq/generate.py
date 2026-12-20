"""توليد سريع بنواة Fused GEMV + CUDA Graph + StaticCache لنماذج ARC (Qwen3.5).

الاستخدام:
    from arc_sq.format import load_arc_fused
    from arc_sq.generate import graph_generate
    model, tok = load_arc_fused("qwen3.5-9b-v3.arc")
    text = tok.apply_chat_template([{"role": "user", "content": "..."}], tokenize=False, add_generation_prompt=True)
    ids = tok([text], return_tensors="pt").input_ids
    out, stats = graph_generate(model, ids, max_new_tokens=80, eos_token_id=tok.eos_token_id)
    print(tok.decode(out, skip_special_tokens=True))

أخذ العينات:
    temperature <= 0 (الافتراضي) = greedy argmax. temperature > 0 = عينات مع top_p اختياري.
"""
import time
import torch


def _build_static_cache(model, max_cache_len, device):
    from transformers import StaticCache
    cfg = model.config
    try:
        return StaticCache(cfg, max_batch_size=1, max_cache_len=max_cache_len, device=device)
    except Exception:
        if hasattr(cfg, "get_text_config"):
            cfg = cfg.get_text_config()
        return StaticCache(cfg, max_batch_size=1, max_cache_len=max_cache_len, device=device)


def _make_pick(device, temperature, top_p):
    """يعيد دالة تختار التوكن التالي: argmax إذا temperature <= 0، وإلا عينات بـtop_p."""
    temp = 0.0 if temperature is None else float(temperature)
    if temp <= 0.0:
        return lambda logits: logits.argmax(dim=-1, keepdim=True)
    p = 1.0 if top_p is None else float(top_p)
    rng = torch.Generator(device=device)
    rng.seed()

    def pick(logits):
        x = logits.float() / temp
        if p < 1.0:
            vals, order = torch.sort(x, descending=True, dim=-1)
            probs = torch.softmax(vals, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            drop = cum > p
            drop[..., 0] = False
            drop[..., 1:] = drop[..., :-1].clone()
            probs = torch.softmax(vals.masked_fill(drop, float("-inf")), dim=-1)
            pos = torch.multinomial(probs, 1, generator=rng)
            return order.gather(-1, pos)
        return torch.multinomial(torch.softmax(x, dim=-1), 1, generator=rng)

    return pick


def _stream(model, input_ids, max_new_tokens, max_cache_len, eos_token_id,
            device, use_graph, verbose, temperature, top_p, stats):
    with torch.no_grad():
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            return
        device = torch.device(device)
        input_ids = input_ids.to(device)
        P = input_ids.shape[1]
        if max_cache_len is None:
            max_cache_len = P + max_new_tokens + 8

        cache = _build_static_cache(model, max_cache_len, device)
        # Qwen3.5 يبني position_ids لمسار decode عبر CPU→GPU إذا كان rope_deltas موجوداً،
        # وهذا غير مسموح داخل CUDA Graph؛ للنص فقط القيمة أصفار فإرجاعها None يعطي نفس النتيجة.
        for obj in (model, getattr(model, "model", None), getattr(getattr(model, "model", None), "language_model", None)):
            if obj is not None and hasattr(obj, "rope_deltas"):
                obj.rope_deltas = None

        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True,
                    cache_position=torch.arange(P, device=device), logits_to_keep=1)
        pick = _make_pick(device, temperature, top_p)
        next_tok = pick(out.logits[:, -1])

        static_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
        static_pos = torch.zeros((1,), dtype=torch.long, device=device)
        static_ids.copy_(next_tok)
        cur = P
        gen_n = 1
        tid = int(next_tok.item())
        stats.setdefault("mode", "eager")
        yield tid
        if eos_token_id is not None and tid == int(eos_token_id):
            return

        graph = None
        out_g = None
        graph_failed = not use_graph
        warm_left = 2
        decode_start = None
        decode_toks = 0
        while gen_n < max_new_tokens:
            static_pos.fill_(cur)
            if graph is not None:
                graph.replay()
                logits = out_g.logits[:, -1]
            else:
                out = model(input_ids=static_ids, past_key_values=cache, use_cache=True,
                            cache_position=static_pos, logits_to_keep=1)
                logits = out.logits[:, -1]
            next_tok = pick(logits)
            if graph is not None and decode_start is None:
                decode_start = time.perf_counter()
            static_ids.copy_(next_tok)
            cur += 1
            gen_n += 1
            tid = int(next_tok.item())
            if graph is not None:
                decode_toks += 1
                dt = max(1e-9, time.perf_counter() - decode_start)
                stats["decode_s"] = dt
                stats["decode_tok_s"] = decode_toks / dt
            yield tid
            if eos_token_id is not None and tid == int(eos_token_id):
                break
            if graph is None and not graph_failed:
                warm_left -= 1
                if warm_left <= 0 and gen_n < max_new_tokens:
                    static_pos.fill_(cur)
                    try:
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            out_g = model(input_ids=static_ids, past_key_values=cache, use_cache=True,
                                          cache_position=static_pos, logits_to_keep=1)
                        torch.cuda.synchronize()
                        graph = g
                        stats["mode"] = "graph"
                    except Exception as e:
                        graph_failed = True
                        out_g = None
                        stats["mode"] = "eager_fallback"
                        if verbose:
                            print(f"[fastgen] graph failed ({type(e).__name__}: {e}); continue eager", flush=True)


@torch.no_grad()
def graph_generate(model, input_ids, max_new_tokens=64, max_cache_len=None,
                   eos_token_id=None, device="cuda", use_graph=True, verbose=False,
                   temperature=0.0, top_p=1.0):
    """توليد: prefill عادي ثم خطوات decode داخل CUDA Graph (argmax افتراضياً).

    يعيد (generated_ids_only_tensor, stats).
    """
    stats = {}
    t0 = time.perf_counter()
    toks = list(_stream(model, input_ids, max_new_tokens, max_cache_len, eos_token_id,
                        device, use_graph, verbose, temperature, top_p, stats))
    stats["time_s"] = time.perf_counter() - t0
    if verbose:
        extra = f" | decode {stats['decode_tok_s']:.2f} tok/s" if "decode_tok_s" in stats else ""
        print(f"[graph_generate] {len(toks)} tok | total {stats['time_s']:.2f}s | mode {stats['mode']}{extra}", flush=True)
    return torch.tensor(toks, dtype=torch.long, device=device), stats


@torch.no_grad()
def graph_generate_stream(model, input_ids, max_new_tokens=64, max_cache_len=None,
                          eos_token_id=None, device="cuda", use_graph=True, verbose=False,
                          temperature=0.0, top_p=1.0):
    """توليد متدفق: ينتج معرّفات التوكنات واحداً تلو الآخر (مع خيار العينات)."""
    yield from _stream(model, input_ids, max_new_tokens, max_cache_len, eos_token_id,
                       device, use_graph, verbose, temperature, top_p, {})
