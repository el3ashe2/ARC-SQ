"""OpenAI-compatible HTTP server for ARC (.arc) models.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream=true SSE, greedy unless temperature > 0)
  POST /v1/completions        (stream=true SSE, greedy unless temperature > 0)

Sampling:
  greedy by default (temperature omitted or 0). Send temperature > 0 for sampling;
  top_p (default 1.0) limits the nucleus.

Example:
  python -m arc_sq.server --arc qwen3.5-0.8b-v3.arc --host 127.0.0.1 --port 8080
  curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"arc","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
"""
import argparse
import gc
import json
import os
import threading
import time
import urllib.request
import uuid

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .format import load_arc_fused
from .generate import graph_generate_stream

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}


def _opt_int(v):
    """يحوّل قيمة خيار إلى int، أو None إذا كانت 'auto'."""
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "auto":
            return None
        return int(s)
    return int(v)


class Settings:
    def __init__(self, args):
        self.arc = args.arc
        self.model_name = args.served_model_name or args.arc.split("/")[-1].removesuffix(".arc")
        self.max_new_tokens = _opt_int(args.max_new_tokens)
        self.max_prompt_tokens = _opt_int(args.max_prompt_tokens)
        self.max_new_cap = _opt_int(args.max_new_cap)
        self.use_graph = not args.no_graph
        self.default_thinking = bool(args.thinking)
        self.device = args.device
        self.verbose = not args.quiet
        self.idle_timeout = float(args.idle_timeout)
        self.no_warmup = bool(args.no_warmup)
        self.embed_cpu = bool(args.embed_cpu)
        self.ollama_url = getattr(args, "ollama_url", "http://127.0.0.1:11434")
        try:
            arc_bytes = os.path.getsize(self.arc)
        except OSError:
            arc_bytes = 0
        self.required_vram_bytes = (arc_bytes + (700 << 20)) if arc_bytes else 0


S = None
MODEL = None
TOKENIZER = None
EOS_IDS = set()
THINK_END_IDS = set()
GEN_LOCK = threading.RLock()
LAST_ACTIVE = time.monotonic()
CREATE_TIME = int(time.time())


def log(*a):
    if S is not None and S.verbose:
        print(*a, flush=True)


def _text_config():
    cfg = getattr(MODEL, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        return cfg.get_text_config()
    return cfg


def _normalize_eos():
    ids = set()
    e = getattr(TOKENIZER, "eos_token_id", None)
    if e is not None:
        ids.update(int(x) for x in (e if isinstance(e, (list, tuple, set)) else [e]))
    gc_cfg = getattr(MODEL, "generation_config", None)
    ev = getattr(gc_cfg, "eos_token_id", None) if gc_cfg is not None else None
    if ev is not None:
        ids.update(int(x) for x in (ev if isinstance(ev, (list, tuple, set)) else [ev]))
    try:
        im_end = TOKENIZER.convert_tokens_to_ids("<|im_end|>")
        if im_end is not None and im_end >= 0:
            ids.add(int(im_end))
    except Exception:
        pass
    return ids


def _normalize_think():
    ids = set()
    try:
        tag = chr(60) + "/think" + chr(62)
        vocab = TOKENIZER.get_vocab()
        if tag in vocab:
            ids.add(int(vocab[tag]))
    except Exception:
        pass
    return ids


def _eos_id():
    return min(EOS_IDS) if EOS_IDS else None


def _load_model(with_tokenizer=True):
    global MODEL, TOKENIZER, EOS_IDS, THINK_END_IDS, LAST_ACTIVE
    cpu_mods = ["model.language_model.embed_tokens"] if S.embed_cpu else None
    t0 = time.perf_counter()
    m, tok, stats = load_arc_fused(
        S.arc, device=S.device, with_tokenizer=with_tokenizer, verbose=S.verbose,
        return_stats=True, cpu_modules=cpu_mods,
    )
    m.eval()
    MODEL = m
    if with_tokenizer:
        TOKENIZER = tok
    EOS_IDS = _normalize_eos()
    THINK_END_IDS = _normalize_think()
    LAST_ACTIVE = time.monotonic()
    log(f"[server] model loaded in {time.perf_counter()-t0:.2f}s | eos={sorted(EOS_IDS)} | think_end={sorted(THINK_END_IDS)} | default_thinking={S.default_thinking} | name={S.model_name}")


def _free_vram_info():
    if not torch.cuda.is_available():
        return None, None
    try:
        free, total = torch.cuda.mem_get_info(torch.device(S.device))
        return int(free), int(total)
    except Exception:
        return None, None


def _kv_bytes_per_token():
    """حجم كاش KV لكل توكن (K+V fp16) لطبقات الانتباه الكامل من إعدادات الموديل."""
    try:
        tc = _text_config()
        if tc is None:
            return None
        layer_types = getattr(tc, "layer_types", None)
        n_layers = int(getattr(tc, "num_hidden_layers", 0) or 0)
        full_layers = sum(1 for t in layer_types if str(t) != "linear_attention") if layer_types else n_layers
        heads = int(getattr(tc, "num_attention_heads", 0) or 0)
        kv_heads = int(getattr(tc, "num_key_value_heads", 0) or heads)
        head_dim = getattr(tc, "head_dim", None)
        if not head_dim:
            hidden = int(getattr(tc, "hidden_size", 0) or 0)
            head_dim = hidden // max(1, heads)
        head_dim = int(head_dim)
        if full_layers <= 0 or kv_heads <= 0 or head_dim <= 0:
            return None
        return full_layers * kv_heads * head_dim * 2 * 2
    except Exception:
        return None


def _auto_tune_limits():
    """يحسب حدود التوكنات تلقائياً من الفيجا الحرة: حجز أمان + كاش KV من إعدادات الموديل."""
    if S.max_new_tokens is not None and S.max_new_cap is not None and S.max_prompt_tokens is not None:
        return
    free, total = _free_vram_info()
    if free is not None:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        free, total = _free_vram_info()
    kv_bpt = _kv_bytes_per_token()
    max_pos = 0
    try:
        max_pos = int(getattr(_text_config(), "max_position_embeddings", 0) or 0)
    except Exception:
        max_pos = 0
    if free is None or not kv_bpt or kv_bpt <= 0:
        defaults = (2048, 4096, 2048)
        names = ("max_new_tokens", "max_new_cap", "max_prompt_tokens")
        vals = [getattr(S, n) for n in names]
        for n, v, d in zip(names, vals, defaults):
            if v is None:
                setattr(S, n, d)
        log(f"[auto] cannot measure VRAM/config; using max_new={S.max_new_tokens} cap={S.max_new_cap} prompt={S.max_prompt_tokens}")
        return
    # حجز الأمان: 15% من الذاكرة الحرة بحد أدنى 512 MiB (للتفعيلات المؤقتة و lm_head ورسم الـgraph)
    reserve = max(512 << 20, int(free * 0.15))
    kv_tokens = max(0, free - reserve) // int(kv_bpt)
    ctx_cap = min(65536, max_pos or 65536, kv_tokens)
    ctx_cap = max(1024, ctx_cap)
    if ctx_cap >= 32768:
        prompt_auto = 8192
    elif ctx_cap >= 16384:
        prompt_auto = 4096
    else:
        prompt_auto = min(2048, max(512, ctx_cap // 4))
    prompt = S.max_prompt_tokens if S.max_prompt_tokens is not None else prompt_auto
    prompt = max(256, min(prompt, max(256, ctx_cap - 256)))
    cap = S.max_new_cap if S.max_new_cap is not None else max(512, min(16384, ctx_cap - prompt))
    cap = max(256, min(cap, ctx_cap - prompt))
    new = S.max_new_tokens if S.max_new_tokens is not None else min(4096, cap)
    S.max_prompt_tokens = prompt
    S.max_new_cap = cap
    S.max_new_tokens = max(1, min(new, cap))
    log(
        f"[auto] free {free/2**20:.0f} MiB / {total/2**20:.0f} MiB | kv {kv_bpt/1024:.1f} KiB/tok | "
        f"reserve {reserve/2**20:.0f} MiB | ctx<={ctx_cap} tok | "
        f"prompt={S.max_prompt_tokens} max_new={S.max_new_tokens} max_new_cap={S.max_new_cap}"
    )


def _ollama_ps(url):
    try:
        with urllib.request.urlopen(url + "/api/ps", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        return [str(m.get("name") or m.get("model")) for m in (data.get("models") or []) if (m.get("name") or m.get("model"))]
    except Exception as e:
        log(f"[vram] cannot query Ollama at {url}: {type(e).__name__}: {e}")
        return []


def _ollama_unload(url, names):
    for name in names:
        try:
            body = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(
                url + "/api/generate", data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                r.read()
            log(f"[vram] asked Ollama to unload {name}")
        except Exception as e:
            log(f"[vram] failed to unload Ollama model {name}: {type(e).__name__}: {e}")


def _prepare_vram():
    """يتأكد من وجود ذاكرة فيجاً كافية قبل تحميل الموديل؛ يفرّغ نماذج Ollama عند الحاجة."""
    need = int(getattr(S, "required_vram_bytes", 0) or 0)
    free, total = _free_vram_info()
    if free is None or need <= 0:
        return
    log(f"[vram] free {free/2**20:.0f} MiB / {total/2**20:.0f} MiB | need ~{need/2**20:.0f} MiB")
    if free >= need:
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    free, total = _free_vram_info()
    if free is not None and free >= need:
        log(f"[vram] after cache clear free {free/2**20:.0f} MiB")
        return
    url = (S.ollama_url or "").rstrip("/")
    if url:
        names = _ollama_ps(url)
        if names:
            log(f"[vram] not enough free VRAM; unloading Ollama models: {names}")
            _ollama_unload(url, names)
            for _ in range(20):
                time.sleep(0.5)
                free, total = _free_vram_info()
                if free is None or free >= need:
                    break
            if free is not None:
                log(f"[vram] after Ollama unload free {free/2**20:.0f} MiB / {total/2**20:.0f} MiB")
    if free is not None and free < need:
        log(f"[vram] warning: free {free/2**20:.0f} MiB < need ~{need/2**20:.0f} MiB; attempting load anyway")


def _ensure_model():
    """يُعيد تحميل الموديل ويُسخّنه إذا كان قد أُفرغ بعد خمول (يُستدعى تحت GEN_LOCK)."""
    global LAST_ACTIVE, MODEL
    if MODEL is not None:
        LAST_ACTIVE = time.monotonic()
        return
    log("[idle] reloading model ...")
    _prepare_vram()
    try:
        _load_model(with_tokenizer=TOKENIZER is None)
    except Exception as e:
        MODEL = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        msg = str(e)
        if "out of memory" in msg.lower() or isinstance(e, MemoryError):
            free, total = _free_vram_info()
            extra = (f"{free/2**20:.0f} MiB free of {total/2**20:.0f} MiB" if free is not None else "unknown free VRAM")
            raise RuntimeError(
                f"Not enough GPU memory to load model ({extra}, need ~{S.required_vram_bytes/2**20:.0f} MiB). "
                "Stop other GPU programs (e.g. Ollama) and retry."
            ) from e
        raise
    if not S.no_warmup:
        _warmup_prefill()
        _warmup_graph()
    _auto_tune_limits()
    LAST_ACTIVE = time.monotonic()
    log("[idle] model ready after reload")


def _unload_model(reason=""):
    global MODEL
    if MODEL is None:
        return
    t0 = time.perf_counter()
    MODEL = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"[idle] unloaded model ({reason}) in {time.perf_counter()-t0:.2f}s; VRAM freed")


def _idle_monitor():
    while True:
        time.sleep(2.0)
        timeout = S.idle_timeout if S is not None else 0
        if timeout <= 0 or MODEL is None:
            continue
        if time.monotonic() - LAST_ACTIVE < timeout:
            continue
        if not GEN_LOCK.acquire(blocking=False):
            continue
        try:
            if MODEL is not None and time.monotonic() - LAST_ACTIVE >= timeout:
                _unload_model(f"idle {timeout:.0f}s")
        finally:
            GEN_LOCK.release()


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "on", "enable", "enabled"):
            return True
        if s in ("0", "false", "no", "off", "disable", "disabled", "none"):
            return False
    return None


def _thinking_requested(body):
    """وضع التفكير من الطلب: chat_template_kwargs ثم الحقول العلوية ثم reasoning_effort ثم الافتراضي."""
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        for k in ("enable_thinking", "thinking"):
            if k in ctk:
                b = _as_bool(ctk[k])
                if b is not None:
                    return b
    for k in ("enable_thinking", "thinking", "think"):
        if k in body:
            b = _as_bool(body[k])
            if b is not None:
                return b
    effort = body.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip():
        return effort.strip().lower() not in ("none", "off", "disable", "disabled", "false", "0")
    if effort is not None:
        b = _as_bool(effort)
        if b is not None:
            return b
    return S.default_thinking


def _parse_sampling(body):
    """يعيد (temperature, top_p). الافتراضي greedy عند غياب temperature أو كونها 0."""
    t = body.get("temperature")
    p = body.get("top_p")
    try:
        temperature = 0.0 if t is None else float(t)
        top_p = 1.0 if p is None else float(p)
    except (TypeError, ValueError):
        raise ValueError("temperature and top_p must be numbers")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if not (0 < top_p <= 1):
        raise ValueError("top_p must be in (0, 1]")
    if temperature == 0:
        return 0.0, 1.0
    return temperature, top_p


def _clamp_max_new(req_max):
    try:
        n = int(req_max if req_max is not None else S.max_new_tokens)
    except (TypeError, ValueError):
        n = S.max_new_tokens
    return max(1, min(n, S.max_new_cap))


def _warmup_prefill():
    """Compile/run the Triton prefill path (layers + chunked lm_head) once."""
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            lm = MODEL.model.language_model if hasattr(MODEL.model, "language_model") else MODEL.model
            ids = TOKENIZER("Hello", return_tensors="pt").input_ids.to(S.device)
            lm(input_ids=ids, use_cache=False)
            head = MODEL.lm_head
            if hasattr(head, "stream") and head.stream is not None:
                chunk = min(8192, head.out_dim)
                w = head.ops.get_scratch(chunk, head.in_dim)
                o0s = {0, ((head.out_dim - 1) // chunk) * chunk}
                for o0 in sorted(o0s):
                    rows = min(chunk, head.out_dim - o0)
                    head.ops.unpacker.unpack_into_f16_tile(
                        head.stream, head.r_max, w[:rows], head.out_dim, o0,
                        code_bits=int(getattr(head, "code_bits", 15)),
                    )
            torch.cuda.synchronize(S.device)
        log(f"[warmup] prefill: {time.perf_counter()-t0:.2f}s")
    except Exception as e:
        log(f"[warmup] prefill skipped: {type(e).__name__}: {e}")


def _warmup_graph():
    """Compile fused decode kernels and capture a small CUDA graph once."""
    t0 = time.perf_counter()
    try:
        text = TOKENIZER.apply_chat_template(
            [{"role": "user", "content": "Say hi"}], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = TOKENIZER([text], return_tensors="pt").input_ids.to(S.device)
        with GEN_LOCK:
            n = 0
            for _ in graph_generate_stream(
                MODEL, ids, max_new_tokens=6, eos_token_id=_eos_id(),
                device=S.device, use_graph=S.use_graph,
            ):
                n += 1
            torch.cuda.synchronize(S.device)
        log(f"[warmup] decode graph: {time.perf_counter()-t0:.2f}s ({n} tokens)")
    except Exception as e:
        log(f"[warmup] decode skipped: {type(e).__name__}: {e}")


def _messages_to_prompt(messages, enable_thinking=False):
    norm = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict):
                    if p.get("type") in ("text", "input_text"):
                        parts.append(str(p.get("text", "")))
                    elif p.get("type") == "image_url":
                        parts.append("[image]")
                elif isinstance(p, str):
                    parts.append(p)
            content = "".join(parts)
        elif content is None:
            content = ""
        norm.append({"role": role, "content": str(content)})
    try:
        return TOKENIZER.apply_chat_template(
            norm, tokenize=False, add_generation_prompt=True, enable_thinking=bool(enable_thinking)
        )
    except Exception:
        try:
            return TOKENIZER.apply_chat_template(
                norm, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except Exception:
            return TOKENIZER.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)


def _encode_prompt(prompt):
    ids = TOKENIZER([prompt], return_tensors="pt").input_ids
    if ids.shape[1] > S.max_prompt_tokens:
        ids = ids[:, -S.max_prompt_tokens:]
    return ids


def _new_id(prefix):
    return f"{prefix}-{uuid.uuid4().hex}"


def _sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def _make_usage(prompt_tokens, completion_tokens):
    return {
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(prompt_tokens + completion_tokens),
    }


def _decode_delta(tokenizer, ids, prev_text):
    text = tokenizer.decode(ids, skip_special_tokens=True)
    delta = text[len(prev_text):] if text.startswith(prev_text) else ""
    return text, delta


app = FastAPI(title="ARC Server", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "model": S.model_name, "arc": S.arc}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": S.model_name,
                "object": "model",
                "created": CREATE_TIME,
                "owned_by": "arc",
            }
        ],
    }


def _run_generation(ids, max_new_tokens, temperature=0.0, top_p=1.0):
    global LAST_ACTIVE
    with GEN_LOCK:
        _ensure_model()
        try:
            for tid in graph_generate_stream(
                MODEL, ids, max_new_tokens=max_new_tokens, eos_token_id=_eos_id(),
                device=S.device, use_graph=S.use_graph,
                temperature=temperature, top_p=top_p,
            ):
                yield int(tid)
        finally:
            LAST_ACTIVE = time.monotonic()


def _collect_tokens(ids, max_new, temperature, top_p):
    generated = []
    finish_reason = "length"
    with torch.no_grad():
        for tid in _run_generation(ids, max_new, temperature, top_p):
            if tid in EOS_IDS:
                finish_reason = "stop"
                break
            generated.append(tid)
            if len(generated) >= max_new:
                break
    return generated, finish_reason


def _split_thinking(generated, enable_thinking):
    """تقسيم توكنات الرد إلى (reasoning_ids, answer_ids) عند وجود توكن إغلاق التفكير."""
    if not enable_thinking:
        return [], list(generated)
    for i, tid in enumerate(generated):
        if tid in THINK_END_IDS:
            return list(generated[:i]), list(generated[i + 1:])
    return list(generated), []


def _error(message, status=400, etype="invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": etype}}, status_code=status)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _error("Invalid JSON body")
    messages = body.get("messages")
    if not messages:
        return _error("messages is required")
    try:
        temperature, top_p = _parse_sampling(body)
    except ValueError as e:
        return _error(str(e))
    stream = bool(body.get("stream", False))
    req_max = body.get("max_completion_tokens") or body.get("max_tokens")
    max_new = _clamp_max_new(req_max)
    model_name = body.get("model") or S.model_name
    include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
    enable_thinking = _thinking_requested(body)
    prompt = _messages_to_prompt(messages, enable_thinking)
    ids = _encode_prompt(prompt)
    prompt_tokens = int(ids.shape[1])
    created = int(time.time())
    cid = _new_id("chatcmpl")
    samp = f" temp={temperature} top_p={top_p}" if temperature > 0 else ""
    log(f"[chat] stream={stream} think={enable_thinking}{samp} prompt={prompt_tokens} max_new={max_new} req_max={req_max or S.max_new_tokens}")

    if not stream:
        try:
            generated, finish_reason = _collect_tokens(ids, max_new, temperature, top_p)
        except Exception as e:
            log(f"[error] {type(e).__name__}: {e}")
            return _error(str(e), 500, "server_error")
        reason_ids, answer_ids = _split_thinking(generated, enable_thinking)
        reasoning = TOKENIZER.decode(reason_ids, skip_special_tokens=True) if reason_ids else ""
        text = TOKENIZER.decode(answer_ids, skip_special_tokens=True) if answer_ids else ""
        log(f"[chat] done finish={finish_reason} completion={len(generated)} reasoning_chars={len(reasoning)} content_chars={len(text)}")
        if enable_thinking and not text and finish_reason == "length":
            log("[chat] warning: max_new_tokens reached while still thinking; increase max_tokens")
        message = {"role": "assistant", "content": text}
        if reasoning:
            message["reasoning_content"] = reasoning
        return JSONResponse({
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }],
            "usage": _make_usage(prompt_tokens, len(generated)),
        })

    def event_stream():
        first = True
        generated = []
        reason_ids = []
        answer_ids = []
        prev_reason = ""
        prev_answer = ""
        in_reason = bool(enable_thinking)
        finish_reason = "length"

        def _chunk(delta_obj):
            return _sse({
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
            })

        try:
            with torch.no_grad():
                for tid in _run_generation(ids, max_new, temperature, top_p):
                    if tid in EOS_IDS:
                        finish_reason = "stop"
                        break
                    generated.append(tid)
                    if in_reason:
                        if tid in THINK_END_IDS:
                            in_reason = False
                            continue
                        reason_ids.append(tid)
                        prev_reason, delta = _decode_delta(TOKENIZER, reason_ids, prev_reason)
                        if first or delta:
                            delta_obj = {"reasoning_content": delta}
                            if first:
                                delta_obj["role"] = "assistant"
                                first = False
                            yield _chunk(delta_obj)
                    else:
                        answer_ids.append(tid)
                        prev_answer, delta = _decode_delta(TOKENIZER, answer_ids, prev_answer)
                        if first or delta:
                            delta_obj = {"content": delta}
                            if first:
                                delta_obj["role"] = "assistant"
                                first = False
                            yield _chunk(delta_obj)
                    if len(generated) >= max_new:
                        finish_reason = "length"
                        break
            log(f"[chat] stream done finish={finish_reason} completion={len(generated)} reasoning_chars={len(prev_reason)} content_chars={len(prev_answer)}")
            if enable_thinking and not answer_ids and finish_reason == "length":
                log("[chat] warning: max_new_tokens reached while still thinking; increase max_tokens")
            final = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            if include_usage:
                final["usage"] = _make_usage(prompt_tokens, len(generated))
            yield _sse(final)
            if include_usage:
                yield _sse({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": _make_usage(prompt_tokens, len(generated)),
                })
            yield "data: [DONE]\n\n"
        except Exception as e:
            log(f"[stream error] {type(e).__name__}: {e}")
            yield _sse({"error": {"message": str(e), "type": "server_error"}})
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/v1/completions")
async def completions(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _error("Invalid JSON body")
    prompt = body.get("prompt", "")
    if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""
    if not isinstance(prompt, str):
        prompt = str(prompt)
    try:
        temperature, top_p = _parse_sampling(body)
    except ValueError as e:
        return _error(str(e))
    stream = bool(body.get("stream", False))
    max_new = _clamp_max_new(body.get("max_tokens"))
    model_name = body.get("model") or S.model_name
    ids = _encode_prompt(prompt)
    prompt_tokens = int(ids.shape[1])
    created = int(time.time())
    cid = _new_id("cmpl")

    if not stream:
        try:
            generated, finish_reason = _collect_tokens(ids, max_new, temperature, top_p)
        except Exception as e:
            return _error(str(e), 500, "server_error")
        text = TOKENIZER.decode(generated, skip_special_tokens=True) if generated else ""
        return JSONResponse({
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
            "usage": _make_usage(prompt_tokens, len(generated)),
        })

    def event_stream():
        generated = []
        prev_text = ""
        finish_reason = "length"
        try:
            with torch.no_grad():
                for tid in _run_generation(ids, max_new, temperature, top_p):
                    if tid in EOS_IDS:
                        finish_reason = "stop"
                        break
                    generated.append(tid)
                    prev_text, delta = _decode_delta(TOKENIZER, generated, prev_text)
                    if delta:
                        yield _sse({
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                        })
                    if len(generated) >= max_new:
                        finish_reason = "length"
                        break
            yield _sse({
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
            })
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield _sse({"error": {"message": str(e), "type": "server_error"}})
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


def main(argv=None):
    """Run the server. ``argv`` defaults to ``sys.argv[1:]``."""
    global S
    ap = argparse.ArgumentParser(description="ARC OpenAI-compatible server")
    ap.add_argument("--arc", required=True, help="Path to .arc model file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--max-new-tokens", default="auto",
                    help="Default max output tokens: integer or 'auto' (default auto)")
    ap.add_argument("--max-prompt-tokens", default="auto",
                    help="Max prompt tokens kept: integer or 'auto' (default auto)")
    ap.add_argument("--idle-timeout", type=float, default=180.0,
                    help="Unload model from GPU after N seconds idle; 0 disables (default 180)")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434",
                    help="Ollama API used to free VRAM before model load; empty disables")
    ap.add_argument("--max-new-cap", default="auto",
                    help="Max max_tokens accepted per request: integer or 'auto' (default auto)")
    ap.add_argument("--embed-cpu", action="store_true", help="Keep quantized embed_tokens on CPU")
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode by default")
    ap.add_argument("--no-graph", action="store_true", help="Disable CUDA Graph (eager decode)")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    S = Settings(args)
    _prepare_vram()
    _load_model(with_tokenizer=True)
    if not args.no_warmup:
        _warmup_prefill()
        _warmup_graph()
    _auto_tune_limits()
    if S.idle_timeout > 0:
        threading.Thread(target=_idle_monitor, daemon=True, name="arc-idle-monitor").start()
        log(f"[idle] unload after {S.idle_timeout:.0f}s idle")
    log(f"[server] ready on http://{args.host}:{args.port}/v1  (model={S.model_name})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=3)


def serve(arc, host="127.0.0.1", port=8092, **options):
    """Programmatic entry point: ``arc_sq.serve("model.arc", port=8092)``.

    ``options`` use the same names as the CLI flags with ``-`` replaced by ``_``
    (e.g. ``embed_cpu=True``, ``max_new_tokens=512``, ``idle_timeout=0``).
    """
    argv = ["--arc", str(arc), "--host", str(host), "--port", str(port)]
    for key, val in options.items():
        flag = "--" + key.replace("_", "-")
        if val is True:
            argv.append(flag)
        elif val is False or val is None:
            continue
        else:
            argv += [flag, str(val)]
    return main(argv)


if __name__ == "__main__":
    main()