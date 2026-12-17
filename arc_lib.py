"""مكتبة ARC لبايثون: تحويل نماذج Hugging Face إلى صيغة .arc وتشغيلها.

الاستخدام السريع:
    import arc_lib

    # 1) تحويل نموذج إلى ملف .arc واحد (v3: ضغط lm_head + Q8 embed + أكواد 16-بت)
    arc_lib.convert("Qwen/Qwen3.5-0.8B", "qwen3.5-0.8b.arc")

    # 2) تشغيل الملف
    m = arc_lib.ARCModel("qwen3.5-0.8b.arc")
    print(m.chat("What is 17*23?"))

    # بث
    for chunk in m.chat_stream("Explain why the sky is blue."):
        print(chunk["text"], end="", flush=True)

سطر الأوامر:
    python arc_lib.py convert --source Qwen/Qwen3.5-0.8B --output qwen3.5-0.8b.arc
    python arc_lib.py run --arc qwen3.5-0.8b.arc --prompt "Hi"
"""
from __future__ import annotations

import argparse
import json
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import torch

from arc_format import load_arc, load_arc_fused, save_arc_streaming
from arc_fastgen import graph_generate, graph_generate_stream


__all__ = [
    "convert",
    "inspect_arc",
    "ARCModel",
    "ChatResult",
]


def _mib(n: int) -> float:
    return n / (1 << 20)


def inspect_arc(path: Union[str, Path]) -> Dict[str, Any]:
    """يقرأ ترويسة ملف .arc ويعيد معلوماته بدون تحميل النموذج."""
    path = Path(path)
    with open(path, "rb") as f:
        magic = f.read(8)
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode("utf-8"))
    n_lin_w = sum(int(l.get("n", 0)) for l in header.get("layers", []))
    comp = int(header.get("compressed_bytes", 0))
    return {
        "path": str(path),
        "format": header.get("format"),
        "version": header.get("version"),
        "model_id": header.get("model_id"),
        "architectures": header.get("architectures"),
        "n_layers": len(header.get("layers", [])),
        "n_linear_weights": n_lin_w,
        "compressed_bytes": comp,
        "compressed_mib": _mib(comp),
        "file_bytes": path.stat().st_size,
        "file_mib": _mib(path.stat().st_size),
        "bits_per_weight": (comp * 8.0 / n_lin_w) if n_lin_w else None,
        "has_lm_head": any(l.get("name") == "lm_head" for l in header.get("layers", [])),
        "quant_embed": bool(header.get("quant_embed")),
        "codes16": all(int(l.get("code_bits", 15)) == 16 for l in header.get("layers", [])) if header.get("layers") else False,
        "has_tokenizer": bool(header.get("tokenizer_files")),
        "arc_params": header.get("arc_params"),
    }


def _arc_output_path(source: Union[str, Path], output: Union[str, Path, None] = None) -> Path:
    """اسم ملف الإخراج: لو لم يُعطَ output يستخدم اسم الموديل الأصلي + .arc."""
    if output is None:
        name = str(source).replace("\\", "/").rstrip("/").split("/")[-1]
        output = name or "model"
    p = Path(output)
    if p.suffix.lower() != ".arc":
        p = Path(str(p) + ".arc")
    return p


def convert(
    source: Union[str, Path],
    output: Union[str, Path, None] = None,
    *,
    with_tokenizer: bool = True,
    local_files_only: bool = False,
    compress_lm_head: bool = True,
    quant_embed: bool = True,
    codes16: bool = True,
    r_bits: int = 5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """يحوّل نموذج Hugging Face (مسار محلي أو model id) إلى ملف .arc واحد.

    الافتراضيات هي إعدادات v3 الموصى بها:
      compress_lm_head=True : ضغط lm_head مع باقي الطبقات الخطية
      quant_embed=True      : تخزين جدول embed_tokens بصيغة Q8
      codes16=True          : تخزين الأكواد 15-بت كـ uint16 (أسرع فك على GPU، +6.25% حجم)

    يعيد قاموس معلومات الملف الناتج.
    """
    t0 = time.perf_counter()
    output = _arc_output_path(source, output)
    stats = save_arc_streaming(
        str(source),
        str(output),
        with_tokenizer=with_tokenizer,
        local_files_only=local_files_only,
        verbose=verbose,
        compress_lm_head=compress_lm_head,
        quant_embed=quant_embed,
        codes16=codes16,
        r_bits=r_bits,
    )
    info = inspect_arc(output)
    info.update({
        "source": str(source),
        "t_pack": stats.get("t_pack"),
        "t_total": stats.get("t_total"),
        "t_wall": time.perf_counter() - t0,
    })
    return info


@dataclass
class ChatResult:
    """نتيجة محادثة غير متدفقة."""
    content: str
    reasoning: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    time_s: float = 0.0
    generated_ids: List[int] = field(default_factory=list)


class ARCModel:
    """نموذج .arc جاهز للتشغيل على GPU (أو CPU مع legacy_unpack=True).

    المعاملات المهمة:
      embed_cpu : إبقاء جدول embed_tokens على الرام لتوفير VRAM (مفيد لـ 9B على 8GB)
      thinking  : الوضع الافتراضي للتفكير في chat()/chat_stream()
      use_graph : استخدام CUDA Graph في التوليد (أسرع، greedy فقط)
      warmup    : تسخين نوى prefill و decode فور التحميل
    """

    def __init__(
        self,
        path: Union[str, Path],
        device: str = "cuda",
        *,
        embed_cpu: bool = False,
        legacy_unpack: bool = False,
        use_graph: bool = True,
        thinking: bool = False,
        max_new_tokens: int = 512,
        max_prompt_tokens: int = 2048,
        warmup: bool = False,
        verbose: bool = True,
    ):
        self.path = Path(path)
        self.device = torch.device(device)
        self.embed_cpu = embed_cpu
        self.use_graph = use_graph
        self.thinking = bool(thinking)
        self.max_new_tokens = int(max_new_tokens)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.verbose = verbose
        self._lock = threading.Lock()
        self.info = inspect_arc(self.path)

        t0 = time.perf_counter()
        use_legacy = legacy_unpack or self.device.type == "cpu"
        if use_legacy:
            self.model, self.tokenizer, self.stats = load_arc(
                str(self.path), device=self.device, with_tokenizer=True,
                verbose=verbose, return_stats=True,
            )
        else:
            cpu_mods = ["model.language_model.embed_tokens"] if embed_cpu else None
            self.model, self.tokenizer, self.stats = load_arc_fused(
                str(self.path), device=self.device, with_tokenizer=True,
                verbose=verbose, return_stats=True, cpu_modules=cpu_mods,
            )
        self.model.eval()
        if self.tokenizer is None:
            raise RuntimeError(".arc file has no tokenizer; convert with with_tokenizer=True")
        self.eos_ids = self._collect_eos_ids()
        self.think_end_ids = self._collect_think_end_ids()
        self.load_s = time.perf_counter() - t0
        self.model_id = self.info.get("model_id") or self.path.stem
        if warmup and not use_legacy:
            self.warmup()

    # ---------- إعدادات ----------

    def _collect_eos_ids(self) -> set:
        ids = set()
        tok = self.tokenizer
        e = getattr(tok, "eos_token_id", None)
        if e is not None:
            if isinstance(e, (list, tuple, set)):
                ids.update(int(x) for x in e)
            else:
                ids.add(int(e))
        gc = getattr(self.model, "generation_config", None)
        ev = getattr(gc, "eos_token_id", None) if gc is not None else None
        if ev is not None:
            if isinstance(ev, (list, tuple, set)):
                ids.update(int(x) for x in ev)
            else:
                ids.add(int(ev))
        try:
            v = tok.convert_tokens_to_ids("<|im_end|>")
            if v is not None and int(v) >= 0:
                ids.add(int(v))
        except Exception:
            pass
        return ids

    def _collect_think_end_ids(self) -> set:
        ids = set()
        try:
            tag = chr(60) + "/think" + chr(62)
            vocab = self.tokenizer.get_vocab()
            if tag in vocab:
                ids.add(int(vocab[tag]))
        except Exception:
            pass
        return ids

    # ---------- التهيئة والتسخين ----------

    def warmup(self, prompt: str = "Say hi") -> float:
        """يسخّن مسار prefill و decode (CUDA Graph) مرة واحدة قبل القياس/الاستخدام."""
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                lm = self.model.model.language_model
                ids = self.tokenizer("Hello", return_tensors="pt").input_ids.to(self.device)
                lm(input_ids=ids, use_cache=False)
                head = self.model.lm_head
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
                torch.cuda.synchronize(self.device)
        except Exception as e:
            if self.verbose:
                print(f"[arc_lib] prefill warmup skipped: {type(e).__name__}: {e}", flush=True)
        try:
            text = self._apply_chat_template(
                [{"role": "user", "content": prompt}], enable_thinking=False
            )
            ids = self._encode_prompt(text)
            with self._lock:
                for _ in graph_generate_stream(
                    self.model, ids, max_new_tokens=6,
                    eos_token_id=min(self.eos_ids) if self.eos_ids else None,
                    device=self.device, use_graph=self.use_graph,
                ):
                    pass
                torch.cuda.synchronize(self.device)
        except Exception as e:
            if self.verbose:
                print(f"[arc_lib] decode warmup skipped: {type(e).__name__}: {e}", flush=True)
        dt = time.perf_counter() - t0
        if self.verbose:
            print(f"[arc_lib] warmup {dt:.2f}s", flush=True)
        return dt

    # ---------- التنسيق والتوكنة ----------

    def _normalize_messages(self, messages: Union[str, Sequence[Dict[str, Any]]]) -> List[Dict[str, str]]:
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        norm = []
        for m in messages:
            if isinstance(m, str):
                norm.append({"role": "user", "content": m})
            elif isinstance(m, dict):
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
                norm.append({"role": str(role), "content": str(content)})
        return norm

    def _apply_chat_template(self, messages: List[Dict[str, str]], enable_thinking: bool) -> str:
        tok = self.tokenizer
        try:
            return tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=bool(enable_thinking),
            )
        except Exception:
            try:
                return tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
            except Exception:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _encode_prompt(self, prompt: str) -> torch.Tensor:
        ids = self.tokenizer([prompt], return_tensors="pt").input_ids
        if ids.shape[1] > self.max_prompt_tokens:
            ids = ids[:, -self.max_prompt_tokens:]
        return ids

    def _eos_arg(self) -> Optional[int]:
        if not self.eos_ids:
            return None
        return sorted(self.eos_ids)[0]

    def _max_new(self, max_new_tokens: Optional[int]) -> int:
        return max(1, int(self.max_new_tokens if max_new_tokens is None else max_new_tokens))

    # ---------- التوليد ----------

    def generate(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        """إكمال نصي خام (بعيداً عن قالب المحادثة). greedy."""
        ids = self._encode_prompt(str(prompt))
        max_new = self._max_new(max_new_tokens)
        with torch.no_grad():
            out, _ = graph_generate(
                self.model, ids, max_new_tokens=max_new,
                eos_token_id=self._eos_arg(), device=self.device,
                use_graph=self.use_graph,
            )
        ids_out = out.tolist()
        cut = len(ids_out)
        for i, tid in enumerate(ids_out):
            if tid in self.eos_ids:
                cut = i
                break
        return self.tokenizer.decode(ids_out[:cut], skip_special_tokens=True)

    def generate_stream(self, prompt: str, max_new_tokens: Optional[int] = None) -> Iterator[str]:
        """إكمال نصي خام متدفق: ينتج مقاطع النص الجديدة (str) لحظة بلحظة."""
        ids = self._encode_prompt(str(prompt))
        max_new = self._max_new(max_new_tokens)
        prompt_tokens = int(ids.shape[1])
        generated: List[int] = []
        prev = ""
        with torch.no_grad():
            for tid in self._run_stream(ids, max_new):
                if tid in self.eos_ids:
                    break
                generated.append(tid)
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
                delta = text[len(prev):] if text.startswith(prev) else ""
                prev = text
                if delta:
                    yield delta
                if len(generated) >= max_new:
                    break

    def _run_stream(self, ids: torch.Tensor, max_new: int) -> Iterator[int]:
        with self._lock:
            for tid in graph_generate_stream(
                self.model, ids, max_new_tokens=max_new,
                eos_token_id=self._eos_arg(), device=self.device,
                use_graph=self.use_graph,
            ):
                yield int(tid)

    def chat(
        self,
        messages: Union[str, Sequence[Dict[str, Any]]],
        *,
        max_new_tokens: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
    ) -> ChatResult:
        """محادثة غير متدفقة. تعيد ChatResult مع content و reasoning منفصلين."""
        norm = self._normalize_messages(messages)
        use_thinking = self.thinking if enable_thinking is None else bool(enable_thinking)
        prompt = self._apply_chat_template(norm, use_thinking)
        ids = self._encode_prompt(prompt)
        prompt_tokens = int(ids.shape[1])
        max_new = self._max_new(max_new_tokens)
        t0 = time.perf_counter()
        generated: List[int] = []
        finish_reason = "length"
        with torch.no_grad():
            for tid in self._run_stream(ids, max_new):
                if tid in self.eos_ids:
                    finish_reason = "stop"
                    break
                generated.append(tid)
                if len(generated) >= max_new:
                    finish_reason = "length"
                    break
        if use_thinking:
            reason_ids, answer_ids = [], []
            found = False
            for i, tid in enumerate(generated):
                if tid in self.think_end_ids:
                    reason_ids = generated[:i]
                    answer_ids = generated[i + 1:]
                    found = True
                    break
            if not found:
                reason_ids = list(generated)
                answer_ids = []
        else:
            reason_ids, answer_ids = [], list(generated)
        content = self.tokenizer.decode(answer_ids, skip_special_tokens=True) if answer_ids else ""
        reasoning = self.tokenizer.decode(reason_ids, skip_special_tokens=True) if reason_ids else ""
        return ChatResult(
            content=content,
            reasoning=reasoning,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(generated),
            finish_reason=finish_reason,
            time_s=time.perf_counter() - t0,
            generated_ids=generated,
        )

    def chat_stream(
        self,
        messages: Union[str, Sequence[Dict[str, Any]]],
        *,
        max_new_tokens: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
    ) -> Iterator[Dict[str, str]]:
        """محادثة متدفقة: ينتج قاموساً لكل مقطع: {"type": "reasoning"|"content", "text": ...}.

        عند فتح التفكير يُرسل نص التفكير أولاً بنوع "reasoning" ثم الإجابة بنوع "content".
        """
        norm = self._normalize_messages(messages)
        use_thinking = self.thinking if enable_thinking is None else bool(enable_thinking)
        prompt = self._apply_chat_template(norm, use_thinking)
        ids = self._encode_prompt(prompt)
        max_new = self._max_new(max_new_tokens)
        generated: List[int] = []
        in_reason = bool(use_thinking)
        reason_ids: List[int] = []
        answer_ids: List[int] = []
        prev_reason = ""
        prev_answer = ""
        with torch.no_grad():
            for tid in self._run_stream(ids, max_new):
                if tid in self.eos_ids:
                    break
                generated.append(tid)
                if in_reason:
                    if tid in self.think_end_ids:
                        in_reason = False
                        continue
                    reason_ids.append(tid)
                    text = self.tokenizer.decode(reason_ids, skip_special_tokens=True)
                    delta = text[len(prev_reason):] if text.startswith(prev_reason) else ""
                    prev_reason = text
                    if delta:
                        yield {"type": "reasoning", "text": delta}
                else:
                    answer_ids.append(tid)
                    text = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
                    delta = text[len(prev_answer):] if text.startswith(prev_answer) else ""
                    prev_answer = text
                    if delta:
                        yield {"type": "content", "text": delta}
                if len(generated) >= max_new:
                    break

    # ---------- إدارة ----------

    def close(self) -> None:
        """يحرر النموذج وذاكرة GPU."""
        self.model = None
        self.tokenizer = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def __enter__(self) -> "ARCModel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# =============================================================================
# سطر الأوامر
# =============================================================================

def _cmd_convert(args: argparse.Namespace) -> int:
    info = convert(
        args.source,
        args.output,
        with_tokenizer=not args.no_tokenizer,
        local_files_only=args.local_files_only,
        compress_lm_head=not args.no_compress_lm_head,
        quant_embed=not args.no_quant_embed,
        codes16=not args.codes15,
        r_bits=args.r_bits,
        verbose=True,
    )
    print(json.dumps({k: v for k, v in info.items() if k not in ("architectures",)}, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    model = ARCModel(
        args.arc,
        device=args.device,
        embed_cpu=args.embed_cpu,
        legacy_unpack=args.legacy_unpack,
        use_graph=not args.no_graph,
        thinking=args.thinking,
        max_new_tokens=args.max_new_tokens,
        warmup=args.warmup,
        verbose=True,
    )
    try:
        if args.prompt is not None:
            messages = []
            if args.system:
                messages.append({"role": "system", "content": args.system})
            messages.append({"role": "user", "content": args.prompt})
            if args.stream:
                for chunk in model.chat_stream(
                    messages, max_new_tokens=args.max_new_tokens,
                    enable_thinking=args.thinking,
                ):
                    print(chunk["text"], end="", flush=True)
                print()
            else:
                res = model.chat(
                    messages, max_new_tokens=args.max_new_tokens,
                    enable_thinking=args.thinking,
                )
                if res.reasoning and args.show_reasoning:
                    print(res.reasoning.strip())
                    print("-" * 40)
                print(res.content.strip())
                print(f"\n[{res.completion_tokens} tok in {res.time_s:.2f}s = "
                      f"{res.completion_tokens / max(res.time_s, 1e-9):.1f} tok/s]")
            return 0

        print("Type a message, or 'exit' to quit.")
        history: List[Dict[str, str]] = []
        if args.system:
            history.append({"role": "system", "content": args.system})
        while True:
            try:
                text = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text.lower() in ("exit", "quit"):
                break
            history.append({"role": "user", "content": text})
            res = model.chat(history, max_new_tokens=args.max_new_tokens,
                             enable_thinking=args.thinking)
            print(f"ARC> {res.content.strip()}")
            history.append({"role": "assistant", "content": res.content})
            if len(history) > 20:
                history = history[-20:]
        return 0
    finally:
        model.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="ARC library: convert HF models to .arc and run them")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("convert", help="Convert a Hugging Face model to a .arc file")
    pc.add_argument("--source", required=True, help="Local model directory or Hugging Face model id")
    pc.add_argument("--output", default=None, help="Output .arc path (default: <model name>.arc)")
    pc.add_argument("--no-tokenizer", action="store_true")
    pc.add_argument("--local-files-only", action="store_true")
    pc.add_argument("--no-compress-lm-head", action="store_true")
    pc.add_argument("--no-quant-embed", action="store_true")
    pc.add_argument("--codes15", action="store_true", help="Use 15-bit packed codes instead of 16-bit (smaller, slower)")
    pc.add_argument("--r-bits", type=int, default=5, help="Bits for R magnitude (5 for v3, 6 for v4)")
    pc.set_defaults(func=_cmd_convert)

    pr = sub.add_parser("run", help="Load a .arc file and chat")
    pr.add_argument("--arc", required=True)
    pr.add_argument("--prompt", default=None, help="One-shot prompt (default: interactive loop)")
    pr.add_argument("--system", default=None)
    pr.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    pr.add_argument("--show-reasoning", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--stream", action="store_true")
    pr.add_argument("--max-new-tokens", type=int, default=512)
    pr.add_argument("--device", default="cuda")
    pr.add_argument("--embed-cpu", action="store_true")
    pr.add_argument("--legacy-unpack", action="store_true")
    pr.add_argument("--no-graph", action="store_true")
    pr.add_argument("--warmup", action="store_true")
    pr.set_defaults(func=_cmd_run)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
