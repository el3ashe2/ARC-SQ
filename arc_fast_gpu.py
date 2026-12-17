"""نسخة GPU (CUDA) من فك arc_t5r5 — ملف منفصل عن نسخة المعالج.

نواة واحدة مدمجة لكل طبقة (numba.cuda) ببلاطة 128(عمود)×64(صف):
- تقرأ 15 بت لكل متجه من stream المضغوط (مع حشو 128 بايت في النهاية للقراءة الآمنة).
- تستخدم جدول الاتجاهات 1024×3 (12 كيلوبايت) وسقف R لكل 32 متجهاً.
- تكتب الناتج مباشرة C-contiguous بشكل float32 أو float16.
البيانات المضغوطة تُحمَّل إلى ذاكرة الـGPU مرة واحدة (.upload / .upload_all)
ثم الفك نفسه (.unpack_f32_dev / .unpack_f16_dev) مجرد تشغيل نواة.
"""
import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    from numba import cuda as _cuda
    from numba import uint32, float32
except Exception:  # pragma: no cover
    _cuda = None


def numba_cuda_ok():
    """True فقط إذا كان numba.cuda متاحاً وقادراً فعلاً على رؤية GPU."""
    try:
        return _cuda is not None and _cuda.is_available()
    except Exception:
        return False


if _cuda is not None:

    @_cuda.jit(cache=True)
    def _arc_unpack_tile128x64_f32(stream, r_max, dirs, out, out_dim, in_dim):
        # Shared memory: 64 rows (i) × 22 uint32 words, stride 23 to avoid bank conflicts
        shw = _cuda.shared.array(shape=(64, 23), dtype=uint32)
        tx = _cuda.threadIdx.x
        ty = _cuda.threadIdx.y
        o0 = _cuda.blockIdx.x * 128
        i0 = _cuda.blockIdx.y * 64
        tid = ty * 32 + tx  # 0..255

        # Load 64 rows * 22 words = 1408 words (6 iterations of 256 threads, guarded)
        for it in range(6):
            idx = tid + it * 256
            if idx < 1408:
                row = idx // 22
                word = idx - row * 22
                i_glob = i0 + row
                if i_glob < in_dim:
                    k_row = i_glob * out_dim + o0
                    src = ((((k_row // 3) * 15) >> 3) + word * 4)
                    b0 = uint32(stream[src])
                    b1 = uint32(stream[src + 1])
                    b2 = uint32(stream[src + 2])
                    b3 = uint32(stream[src + 3])
                    shw[row, word] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        _cuda.syncthreads()

        for half in range(2):
            il = tx + half * 32
            i = i0 + il
            if i < in_dim:
                k_row = i * out_dim + o0
                bstart = (((k_row // 3) * 15) >> 3)
                for r in range(16):
                    ol = ty + r * 8
                    o = o0 + ol
                    if o < out_dim:
                        k = k_row + ol
                        j = k // 3
                        c = k - 3 * j
                        bit = j * 15 - bstart * 8
                        wi = bit >> 5
                        s = bit & 31
                        w0 = shw[il, wi]
                        w1 = shw[il, wi + 1]
                        if s > 17:
                            v = (w0 >> uint32(s)) | (w1 << uint32(32 - s))
                        else:
                            v = w0 >> uint32(s)
                        code = v & uint32(0x7FFF)
                        di = code & uint32(1023)
                        sc = (float32(code >> uint32(10)) / float32(31.0)) * r_max[j >> 5]
                        out[o, i] = dirs[di, c] * sc

    @_cuda.jit(cache=True)
    def _arc_unpack_tile128x64_f16(stream, r_max, dirs, out, out_dim, in_dim):
        shw = _cuda.shared.array(shape=(64, 23), dtype=uint32)
        tx = _cuda.threadIdx.x
        ty = _cuda.threadIdx.y
        o0 = _cuda.blockIdx.x * 128
        i0 = _cuda.blockIdx.y * 64
        tid = ty * 32 + tx

        for it in range(6):
            idx = tid + it * 256
            if idx < 1408:
                row = idx // 22
                word = idx - row * 22
                i_glob = i0 + row
                if i_glob < in_dim:
                    k_row = i_glob * out_dim + o0
                    src = ((((k_row // 3) * 15) >> 3) + word * 4)
                    b0 = uint32(stream[src])
                    b1 = uint32(stream[src + 1])
                    b2 = uint32(stream[src + 2])
                    b3 = uint32(stream[src + 3])
                    shw[row, word] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        _cuda.syncthreads()

        for half in range(2):
            il = tx + half * 32
            i = i0 + il
            if i < in_dim:
                k_row = i * out_dim + o0
                bstart = (((k_row // 3) * 15) >> 3)
                for r in range(16):
                    ol = ty + r * 8
                    o = o0 + ol
                    if o < out_dim:
                        k = k_row + ol
                        j = k // 3
                        c = k - 3 * j
                        bit = j * 15 - bstart * 8
                        wi = bit >> 5
                        s = bit & 31
                        w0 = shw[il, wi]
                        w1 = shw[il, wi + 1]
                        if s > 17:
                            v = (w0 >> uint32(s)) | (w1 << uint32(32 - s))
                        else:
                            v = w0 >> uint32(s)
                        code = v & uint32(0x7FFF)
                        di = code & uint32(1023)
                        sc = (float32(code >> uint32(10)) / float32(31.0)) * r_max[j >> 5]
                        out[o, i] = np.float16(dirs[di, c] * sc)


class ArcGpuUnpacker:
    """فك طبقات arc على CUDA: جدول الاتجاهات يبقى على الجهاز."""

    def __init__(self, dir_table, device="cuda"):
        if _cuda is None:
            raise RuntimeError("numba.cuda is not available")
        if torch is None:
            raise RuntimeError("torch is not available")
        if not _cuda.is_available():
            raise RuntimeError("CUDA GPU is not available")
        self.device = torch.device(device)
        self.dirs_np = np.ascontiguousarray(dir_table, dtype=np.float32)
        self.dirs_t = torch.from_numpy(self.dirs_np).to(self.device)
        self._d_dirs = _cuda.as_cuda_array(self.dirs_t)

    def upload(self, p):
        """يحوّل طبقة مضغوطة (NumPy) إلى مصفوفات جاهزة على الـGPU."""
        stream = np.zeros(p["stream"].size + 128, dtype=np.uint8)
        stream[: p["stream"].size] = p["stream"]
        d_stream = torch.from_numpy(stream).to(self.device)
        r_max = np.ascontiguousarray(p["r_max"], dtype=np.float32)
        d_rmax = torch.from_numpy(r_max).to(self.device)
        return {
            "stream": d_stream,
            "r_max": d_rmax,
            "shape": p["shape"],
            "nv": p["nv"],
            "n": p["n"],
        }

    def upload_all(self, packed_list):
        return [self.upload(p) for p in packed_list]

    def _launch(self, g, dtype):
        out_dim, in_dim = g["shape"]
        blocks = ((out_dim + 127) // 128, (in_dim + 63) // 64)
        d_stream = _cuda.as_cuda_array(g["stream"])
        d_rmax = _cuda.as_cuda_array(g["r_max"])
        if dtype == torch.float32:
            out = torch.empty((out_dim, in_dim), dtype=torch.float32, device=self.device)
            _arc_unpack_tile128x64_f32[blocks, (32, 8)](
                d_stream, d_rmax, self._d_dirs, _cuda.as_cuda_array(out), out_dim, in_dim
            )
        else:
            out = torch.empty((out_dim, in_dim), dtype=torch.float16, device=self.device)
            _arc_unpack_tile128x64_f16[blocks, (32, 8)](
                d_stream, d_rmax, self._d_dirs, _cuda.as_cuda_array(out), out_dim, in_dim
            )
        return out

    def unpack_f32_dev(self, g):
        return self._launch(g, torch.float32)

    def unpack_f16_dev(self, g):
        return self._launch(g, torch.float16)

    def unpack_into_f16(self, stream_t, r_max_t, out):
        """يفك خطاً مضغوطاً على GPU ويكتب الناتج fp16 داخل مصفوفة out الجاهزة (بدون تخصيص)."""
        out_dim, in_dim = out.shape
        out = out.detach()
        blocks = ((out_dim + 127) // 128, (in_dim + 63) // 64)
        _arc_unpack_tile128x64_f16[blocks, (32, 8)](
            _cuda.as_cuda_array(stream_t),
            _cuda.as_cuda_array(r_max_t),
            self._d_dirs,
            _cuda.as_cuda_array(out),
            out_dim,
            in_dim,
        )

    def unpack_into_f32(self, stream_t, r_max_t, out):
        out_dim, in_dim = out.shape
        out = out.detach()
        blocks = ((out_dim + 127) // 128, (in_dim + 63) // 64)
        _arc_unpack_tile128x64_f32[blocks, (32, 8)](
            _cuda.as_cuda_array(stream_t),
            _cuda.as_cuda_array(r_max_t),
            self._d_dirs,
            _cuda.as_cuda_array(out),
            out_dim,
            in_dim,
        )

    def unpack_f32(self, p):
        return self.unpack_f32_dev(self.upload(p))

    def unpack_f16(self, p):
        return self.unpack_f16_dev(self.upload(p))

    def warmup(self, shape=(64, 64)):
        """ترجمة النواتين وتسخينهما مرة واحدة (خارج زمن القياس)."""
        from arc_fast import pack_codes15

        rng = np.random.default_rng(0)
        W = rng.standard_normal(shape).astype(np.float32) * 0.05
        flat = W.flatten(order="F")
        n = flat.size
        pad = (-n) % 3
        if pad:
            flat = np.pad(flat, (0, pad))
        nv = flat.size // 3
        codes = rng.integers(0, 32768, size=nv, dtype=np.uint32)
        pad_g = (-nv) % 32
        r_max = np.ones((nv + pad_g) // 32, dtype=np.float16)
        p = {
            "stream": pack_codes15(codes),
            "r_max": r_max,
            "nv": nv,
            "n": n,
            "pad": pad,
            "shape": shape,
        }
        g = self.upload(p)
        self.unpack_f32_dev(g)
        self.unpack_f16_dev(g)
        torch.cuda.synchronize(self.device)
