"""بديل PyTorch خالص لنواة فك arc_t5r5 ونواة Fused Arc-MatMul عند غياب numba.cuda.

نفس واجهة ArcGpuUnpacker / ArcFusedOps / ArcLinear لكن الفك يتم بعمليات PyTorch
على الـGPU (إزاحات uint64 عبر int64) والطبقة تُفك في Scratchpad مشترك fp16 ثم
يُستدعى cuBLAS عبر F.linear.
"""
import numpy as np
import torch
import torch.nn.functional as F


class TorchArcUnpacker:
    """فك arc_t5r5 بعمليات PyTorch على الجهاز (GPU أو CPU)."""

    def __init__(self, dir_table, device="cuda"):
        self.device = torch.device(device)
        self.dirs = torch.from_numpy(
            np.ascontiguousarray(dir_table, dtype=np.float32)
        ).to(self.device)
        self.r_bits = 5  # updated per layer by the loader (6 for ARC v4)

    def _unpack(self, stream_t, r_max_t, out_dim, in_dim, n, nv, dtype, code_bits=15, r_bits=None):
        m = 0xFFFF if int(code_bits) == 16 else 0x7FFF
        if int(code_bits) == 16:
            n2 = (nv * 2 // 2) * 2
            codes = stream_t[: 2 * nv].view(torch.int16).to(torch.int32) & m
        else:
            g = (nv + 7) // 8
            s = stream_t[: g * 15].view(g, 15)
            buf = torch.zeros((g, 16), dtype=torch.uint8, device=stream_t.device)
            buf[:, :15] = s
            u = buf.view(torch.int64)
            lo = u[:, 0]
            hi = u[:, 1]
            codes = torch.stack(
                (
                    lo & m,
                    (lo >> 15) & m,
                    (lo >> 30) & m,
                    (lo >> 45) & m,
                    ((lo >> 60) & 0xF) | ((hi & 0x7FF) << 4),
                    (hi >> 11) & m,
                    (hi >> 26) & m,
                    (hi >> 41) & m,
                ),
                dim=1,
            ).to(torch.int32).ravel()[:nv]
        dir_idx = (codes & 1023).to(torch.long)
        r_idx = (codes >> 10).to(torch.float32)
        rec = self.dirs.index_select(0, dir_idx)
        sc = r_max_t.repeat_interleave(32)[:nv]
        if r_bits is None:
            r_bits = getattr(self, "r_bits", 5)
        r_levels = float((1 << int(r_bits)) - 1)
        R = (r_idx / r_levels) * sc
        recf = rec.ravel() * R.repeat_interleave(3)
        flat = recf[:n].reshape(in_dim, out_dim).t().contiguous()
        return flat.to(dtype)

    def unpack_into_f16(self, stream_t, r_max_t, out, code_bits=15, r_bits=None):
        """يفك خطاً مضغوطاً ويكتب الناتج fp16 داخل out (out_dim, in_dim)."""
        out_dim, in_dim = out.shape
        n = out_dim * in_dim
        nv = (n + 2) // 3
        w = self._unpack(stream_t, r_max_t, out_dim, in_dim, n, nv, torch.float16, code_bits, r_bits)
        out.detach().copy_(w)

    def unpack_into_f16_tile(self, stream_t, r_max_t, out, out_dim_full, o0=0, code_bits=15, r_bits=None):
        """بديل بطيء (يفك كامل المصفوفة ثم يقتطع الصفوف) — يُستخدم فقط بدون Triton."""
        rows, in_dim = out.shape
        n = int(out_dim_full) * int(in_dim)
        nv = (n + 2) // 3
        w = self._unpack(stream_t, r_max_t, int(out_dim_full), int(in_dim), n, nv,
                         torch.float16, code_bits, r_bits)
        out.detach().copy_(w[int(o0):int(o0) + rows])

    def upload(self, p):
        stream = np.zeros(p["stream"].size + 128, dtype=np.uint8)
        stream[: p["stream"].size] = p["stream"]
        return {
            "stream": torch.from_numpy(stream).to(self.device),
            "r_max": torch.from_numpy(
                np.ascontiguousarray(p["r_max"], dtype=np.float32)
            ).to(self.device),
            "shape": p["shape"],
            "nv": int(p["nv"]),
            "n": int(p["n"]),
            "code_bits": int(p.get("code_bits", 15)),
            "r_bits": int(p.get("r_bits", 5)),
        }

    def unpack_f16_dev(self, g):
        out_dim, in_dim = g["shape"]
        return self._unpack(
            g["stream"], g["r_max"], out_dim, in_dim, g["n"], g["nv"], torch.float16,
            g.get("code_bits", 15), g.get("r_bits", None),
        )

    def unpack_f32_dev(self, g):
        out_dim, in_dim = g["shape"]
        return self._unpack(
            g["stream"], g["r_max"], out_dim, in_dim, g["n"], g["nv"], torch.float32,
            g.get("code_bits", 15), g.get("r_bits", None),
        )

    def warmup(self, shape=(64, 64)):
        pass


class TorchArcFusedOps:
    """جدول الاتجاهات + Scratchpad مشترك fp16 (يفضّل نواة Triton إن توفرت)."""

    def __init__(self, dir_table, device="cuda", scratch_elems=0):
        self.device = torch.device(device)
        self.unpacker = make_unpacker(dir_table, device=device)
        self.scratch = None
        self.part = None
        if scratch_elems > 0:
            self.scratch = torch.empty(
                int(scratch_elems), dtype=torch.float16, device=self.device
            )

    def get_part(self, out_dim):
        need = 3 * int(out_dim)
        if self.part is None or self.part.numel() < need:
            self.part = torch.empty(need, dtype=torch.float32, device=self.device)
        return self.part[:need]

    def get_scratch(self, out_dim, in_dim):
        n = int(out_dim) * int(in_dim)
        if self.scratch is None or self.scratch.numel() < n:
            self.scratch = torch.empty(n, dtype=torch.float16, device=self.device)
        return self.scratch[:n].view(out_dim, in_dim)

    def has_fused_gemv(self):
        return hasattr(self.unpacker, "fused_gemv")

    def can_vec(self):
        return hasattr(self.unpacker, "fused_gemv_vec")

    def fused_gemv(self, x, stream, r_max, out, out_dim_full, o0=0, code_bits=15):
        if self.can_vec() and o0 == 0 and out.shape[0] == out_dim_full:
            return self.unpacker.fused_gemv_vec(
                x, stream, r_max, out, out_dim_full, self.get_part(out_dim_full),
                code_bits=code_bits,
            )
        return self.unpacker.fused_gemv(x, stream, r_max, out, out_dim_full, o0,
                                        code_bits=code_bits)

    def warmup(self):
        pass


class TorchArcLinear(torch.nn.Module):
    """بديل nn.Linear: يفك الطبقة في Scratchpad ثم F.linear (cuBLAS)."""

    def __init__(self, out_dim, in_dim, bias=False, ops=None, dtype=torch.float16):
        super().__init__()
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.in_features = self.in_dim
        self.out_features = self.out_dim
        self.ops = ops
        self.stream = None
        self.r_max = None
        self.code_bits = 15
        self.r_bits = 5
        if bias:
            self.bias = torch.nn.Parameter(
                torch.empty(out_dim, dtype=dtype, device="meta")
            )
        else:
            self.register_parameter("bias", None)

    def set_compressed(self, stream, r_max):
        self.stream = stream.detach()
        self.r_max = r_max.detach()

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_dim)
        if (x2.shape[0] == 1 and x.is_cuda and self.ops is not None
                and hasattr(self.ops, "has_fused_gemv") and self.ops.has_fused_gemv()):
            xin = x2[0] if x2.dtype == torch.float16 else x2[0].to(torch.float16)
            if not xin.is_contiguous():
                xin = xin.contiguous()
            out = torch.empty((1, self.out_dim), dtype=torch.float16, device=x.device)
            self.ops.fused_gemv(xin, self.stream, self.r_max, out[0], self.out_dim, 0,
                                code_bits=self.code_bits)
            if self.bias is not None:
                out = out + self.bias
            if x.dtype != torch.float16:
                out = out.to(x.dtype)
            return out.reshape(orig_shape[:-1] + (self.out_dim,))
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        w = self.ops.get_scratch(self.out_dim, self.in_dim)
        self.ops.unpacker.unpack_into_f16(self.stream, self.r_max, w, code_bits=self.code_bits)
        xin = x2 if x2.dtype == torch.float16 else x2.to(torch.float16)
        out = F.linear(xin, w)
        if self.bias is not None:
            out = out + self.bias
        if x.dtype != torch.float16:
            out = out.to(x.dtype)
        return out.reshape(orig_shape[:-1] + (self.out_dim,))


class ChunkedArcLinear(torch.nn.Module):
    """lm_head مضغوط بـ arc_t5r5: يفك صفوف الإخراج على شكل شرائح صغيرة ويراكم الناتج.

    يوفّر ذاكرة الوزن الكاملة (fp16 2GB لـ 248320×4096) فلا يُخصص سوى شريحة
    scratch بحجم chunk×in_dim داخل الـScratchpad المشترك.
    """

    def __init__(self, out_dim, in_dim, ops=None, chunk=8192, bias=False, dtype=torch.float16):
        super().__init__()
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.in_features = self.in_dim
        self.out_features = self.out_dim
        self.ops = ops
        self.chunk = int(chunk)
        self.stream = None
        self.r_max = None
        self.code_bits = 15
        self.r_bits = 5
        if bias:
            self.bias = torch.nn.Parameter(
                torch.empty(out_dim, dtype=dtype, device="meta")
            )
        else:
            self.register_parameter("bias", None)

    def set_compressed(self, stream, r_max):
        self.stream = stream.detach()
        self.r_max = r_max.detach()

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_dim)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        xin = x2 if x2.dtype == torch.float16 else x2.to(torch.float16)
        if (x2.shape[0] == 1 and x.is_cuda and self.ops is not None
                and hasattr(self.ops, "has_fused_gemv") and self.ops.has_fused_gemv()):
            out = torch.empty((1, self.out_dim), dtype=torch.float16, device=x.device)
            xrow = xin[0] if xin.is_contiguous() else xin[0].contiguous()
            if hasattr(self.ops, "can_vec") and self.ops.can_vec():
                self.ops.fused_gemv(xrow, self.stream, self.r_max, out[0], self.out_dim, 0,
                                    code_bits=self.code_bits)
            else:
                for o0 in range(0, self.out_dim, self.chunk):
                    o1 = min(o0 + self.chunk, self.out_dim)
                    self.ops.fused_gemv(xrow, self.stream, self.r_max, out[0, o0:o1],
                                        self.out_dim, o0, code_bits=self.code_bits)
            if self.bias is not None:
                out = out + self.bias
            if x.dtype != torch.float16:
                out = out.to(x.dtype)
            return out.reshape(orig_shape[:-1] + (self.out_dim,))
        out = torch.empty((x2.shape[0], self.out_dim), dtype=torch.float16, device=x.device)
        for o0 in range(0, self.out_dim, self.chunk):
            o1 = min(o0 + self.chunk, self.out_dim)
            w = self.ops.get_scratch(o1 - o0, self.in_dim)
            self.ops.unpacker.unpack_into_f16_tile(self.stream, self.r_max, w, self.out_dim, o0,
                                                   code_bits=self.code_bits)
            out[:, o0:o1] = F.linear(xin, w)
        if self.bias is not None:
            out = out + self.bias
        if x.dtype != torch.float16:
            out = out.to(x.dtype)
        return out.reshape(orig_shape[:-1] + (self.out_dim,))


class Q8Embedding(torch.nn.Module):
    """embed_tokens مضغوط Q8 (per-row symmetric): q int8 + scale fp32 لكل صف.

    البحث يتم بجمع الصفوف ثم فك التكميم على الطاير (لا يُخصص جدول fp16 كامل).
    """

    def __init__(self, num_embeddings, embedding_dim, device="cuda"):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.register_buffer(
            "q", torch.empty((self.num_embeddings, self.embedding_dim), dtype=torch.int8, device=device)
        )
        self.register_buffer(
            "scales", torch.empty(self.num_embeddings, dtype=torch.float32, device=device)
        )

    def forward(self, ids):
        flat = ids.reshape(-1)
        if self.q.device != flat.device:
            flat = flat.to(self.q.device)
        q = self.q.index_select(0, flat).to(dtype=torch.float16, device=ids.device)
        s = self.scales.index_select(0, flat).to(dtype=torch.float16, device=ids.device).unsqueeze(-1)
        out = q * s
        return out.reshape(*ids.shape, self.embedding_dim)


def make_unpacker(dir_table, device="cuda"):
    """يختار أسرع مفكك متاح: Triton (على CUDA فقط) ثم Torch."""
    if str(device).startswith("cuda"):
        try:
            from .triton_gpu import TritonArcUnpacker, triton_ok
            if triton_ok():
                return TritonArcUnpacker(dir_table, device=device)
        except Exception:
            pass
    return TorchArcUnpacker(dir_table, device=device)
