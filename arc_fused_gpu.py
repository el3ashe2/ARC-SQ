"""Fused Arc-MatMul على CUDA: يفك أوزان arc_t5r5 على الطاير داخل الذاكرة المشتركة
ويضربها في X مباشرة، بدون تخصيص مصفوفة fp16 كاملة للوزن في VRAM.

- _arc_gemv_m1: لطبقة M=1 (decode): بلوك 128 خيطاً لـ128 عمود إخراج، بلاطة إدخال 64.
- _arc_gemm: للحزم M>1 (prefill/PPL): بلاطة 32(صف) × 64(عمود) × 32(إدخال)، 256 خيطاً.
- ArcLinear: بديل torch.nn.Linear يحمل views مضغوطة (stream + r_max) من ملف .arc.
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

from arc_fast_gpu import ArcGpuUnpacker

# عتبة استخدام Scratchpad + cuBLAS بدلاً من نواة GEMM المدمجة
SCRATCH_MIN_M = 16


if _cuda is not None:

    @_cuda.jit(cache=True)
    def _arc_gemv_m1(stream, r_max, dirs, x, out, out_dim, in_dim):
        # Shared: 64 rows (i) × 22 uint32 words (128 outputs × 5 bits) + 64 X values
        shw = _cuda.shared.array(shape=(64, 22), dtype=uint32)
        shx = _cuda.shared.array(shape=(64,), dtype=float32)
        tx = _cuda.threadIdx.x  # 0..127 = output local index
        o0 = _cuda.blockIdx.x * 128
        o = o0 + tx
        acc = float32(0.0)

        for k0 in range(0, in_dim, 64):
            # Load compressed tile 64×22 = 1408 words with 128 threads (11 iters)
            for it in range(11):
                idx = tx + it * 128
                if idx < 1408:
                    row = idx // 22
                    word = idx - row * 22
                    ig = k0 + row
                    if ig < in_dim:
                        krow = ig * out_dim + o0
                        src = (((krow // 3) * 15) >> 3) + word * 4
                        b0 = uint32(stream[src])
                        b1 = uint32(stream[src + 1])
                        b2 = uint32(stream[src + 2])
                        b3 = uint32(stream[src + 3])
                        shw[row, word] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                    else:
                        shw[row, word] = uint32(0)
            if tx < 64:
                ig = k0 + tx
                if ig < in_dim:
                    shx[tx] = float32(x[0, ig])
                else:
                    shx[tx] = float32(0.0)
            _cuda.syncthreads()

            if o < out_dim:
                for row in range(64):
                    ig = k0 + row
                    if ig < in_dim:
                        krow = ig * out_dim + o0
                        bstart = (((krow // 3) * 15) >> 3)
                        k = krow + tx
                        j = k // 3
                        c = k - 3 * j
                        bit = j * 15 - bstart * 8
                        wi = bit >> 5
                        s = bit & 31
                        w0 = shw[row, wi]
                        w1 = shw[row, wi + 1]
                        if s > 17:
                            v = (w0 >> uint32(s)) | (w1 << uint32(32 - s))
                        else:
                            v = w0 >> uint32(s)
                        code = v & uint32(0x7FFF)
                        di = code & uint32(1023)
                        sc = (float32(code >> uint32(10)) / float32(31.0)) * r_max[j >> 5]
                        acc += dirs[di, c] * sc * shx[row]
            _cuda.syncthreads()

        if o < out_dim:
            out[0, o] = np.float16(acc)

    @_cuda.jit(cache=True)
    def _arc_gemm(stream, r_max, dirs, x, out, M, out_dim, in_dim):
        # Tile: BM=32 tokens, BN=64 outputs, BK=32 inputs.
        # 256 threads: tx=tid&31 covers n (2 per thread), ty=tid>>5 covers m (4 per thread).
        shc = _cuda.shared.array(shape=(32, 12), dtype=uint32)
        shw = _cuda.shared.array(shape=(32, 64), dtype=float32)
        shx = _cuda.shared.array(shape=(32, 32), dtype=float32)
        tid = _cuda.threadIdx.x
        tx = tid & 31
        ty = tid >> 5
        n0 = _cuda.blockIdx.x * 64
        m0 = _cuda.blockIdx.y * 32

        a00 = float32(0.0)
        a01 = float32(0.0)
        a10 = float32(0.0)
        a11 = float32(0.0)
        a20 = float32(0.0)
        a21 = float32(0.0)
        a30 = float32(0.0)
        a31 = float32(0.0)

        for k0 in range(0, in_dim, 32):
            # 1) Load compressed tile 32×12 = 384 words
            for it in range(2):
                idx = tid + it * 256
                if idx < 384:
                    row = idx // 12
                    word = idx - row * 12
                    ig = k0 + row
                    if ig < in_dim:
                        krow = ig * out_dim + n0
                        src = (((krow // 3) * 15) >> 3) + word * 4
                        b0 = uint32(stream[src])
                        b1 = uint32(stream[src + 1])
                        b2 = uint32(stream[src + 2])
                        b3 = uint32(stream[src + 3])
                        shc[row, word] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                    else:
                        shc[row, word] = uint32(0)
            _cuda.syncthreads()

            # 2) Unpack 32×64 = 2048 weights into shared fp32 (8 per thread)
            for e in range(8):
                idx = tid + e * 256
                row = idx >> 6
                col = idx & 63
                ig = k0 + row
                if ig < in_dim and (n0 + col) < out_dim:
                    krow = ig * out_dim + n0
                    bstart = (((krow // 3) * 15) >> 3)
                    k = krow + col
                    j = k // 3
                    c = k - 3 * j
                    bit = j * 15 - bstart * 8
                    wi = bit >> 5
                    s = bit & 31
                    w0 = shc[row, wi]
                    w1 = shc[row, wi + 1]
                    if s > 17:
                        v = (w0 >> uint32(s)) | (w1 << uint32(32 - s))
                    else:
                        v = w0 >> uint32(s)
                    code = v & uint32(0x7FFF)
                    di = code & uint32(1023)
                    sc = (float32(code >> uint32(10)) / float32(31.0)) * r_max[j >> 5]
                    shw[row, col] = dirs[di, c] * sc
                else:
                    shw[row, col] = float32(0.0)

            # 3) Load X tile 32×32 = 1024 elements (4 per thread)
            for e in range(4):
                idx = tid + e * 256
                ml = idx >> 5
                kl = idx & 31
                mg = m0 + ml
                kg = k0 + kl
                if mg < M and kg < in_dim:
                    shx[ml, kl] = float32(x[mg, kg])
                else:
                    shx[ml, kl] = float32(0.0)
            _cuda.syncthreads()

            # 4) 8 FMAs per k per thread
            for kk in range(32):
                w0 = shw[kk, tx]
                w1 = shw[kk, tx + 32]
                xv0 = shx[ty, kk]
                xv1 = shx[ty + 8, kk]
                xv2 = shx[ty + 16, kk]
                xv3 = shx[ty + 24, kk]
                a00 += xv0 * w0
                a01 += xv0 * w1
                a10 += xv1 * w0
                a11 += xv1 * w1
                a20 += xv2 * w0
                a21 += xv2 * w1
                a30 += xv3 * w0
                a31 += xv3 * w1
            _cuda.syncthreads()

        mg0 = m0 + ty
        mg1 = mg0 + 8
        mg2 = mg0 + 16
        mg3 = mg0 + 24
        ng0 = n0 + tx
        ng1 = ng0 + 32
        if ng0 < out_dim:
            if mg0 < M:
                out[mg0, ng0] = np.float16(a00)
            if mg1 < M:
                out[mg1, ng0] = np.float16(a10)
            if mg2 < M:
                out[mg2, ng0] = np.float16(a20)
            if mg3 < M:
                out[mg3, ng0] = np.float16(a30)
        if ng1 < out_dim:
            if mg0 < M:
                out[mg0, ng1] = np.float16(a01)
            if mg1 < M:
                out[mg1, ng1] = np.float16(a11)
            if mg2 < M:
                out[mg2, ng1] = np.float16(a21)
            if mg3 < M:
                out[mg3, ng1] = np.float16(a31)


class ArcFusedOps:
    """جدول الاتجاهات على الجهاز + Scratchpad مشترك + تسخين النوى."""

    def __init__(self, dir_table, device="cuda", scratch_elems=0):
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
        self.unpacker = ArcGpuUnpacker(dir_table, device=self.device)
        self.scratch = None
        if scratch_elems > 0:
            self.scratch = torch.empty(
                int(scratch_elems), dtype=torch.float16, device=self.device
            )

    def get_scratch(self, out_dim, in_dim):
        """يعيد مصفوفة مؤقتة fp16 بشكل (out_dim, in_dim) تُعاد استخدامها لكل الطبقات."""
        n = int(out_dim) * int(in_dim)
        if self.scratch is None or self.scratch.numel() < n:
            self.scratch = torch.empty(n, dtype=torch.float16, device=self.device)
        return self.scratch[:n].view(out_dim, in_dim)

    def warmup(self):
        """ترجمة النوى وتسخينها مرة واحدة (خارج زمن القياس)."""
        out_dim, in_dim = 64, 64
        stream = torch.zeros(8192, dtype=torch.uint8, device=self.device)
        r_max = torch.ones(512, dtype=torch.float32, device=self.device)
        x = torch.zeros((64, in_dim), dtype=torch.float16, device=self.device)
        out = torch.empty((64, out_dim), dtype=torch.float16, device=self.device)
        d_stream = _cuda.as_cuda_array(stream)
        d_rmax = _cuda.as_cuda_array(r_max)
        d_x = _cuda.as_cuda_array(x)
        d_out = _cuda.as_cuda_array(out)
        _arc_gemv_m1[((out_dim + 127) // 128,), (128,)](
            d_stream, d_rmax, self._d_dirs, d_x, d_out, out_dim, in_dim
        )
        _arc_gemm[((out_dim + 63) // 64, (64 + 31) // 32), (256,)](
            d_stream, d_rmax, self._d_dirs, d_x, d_out, 64, out_dim, in_dim
        )
        # نواة فك fp16 المستخدمة مع Scratchpad + cuBLAS
        self.unpacker.warmup(shape=(64, 64))
        torch.cuda.synchronize(self.device)


class ArcLinear(torch.nn.Module):
    """بديل nn.Linear: يخزن الوزن مضغوطاً (stream + r_max) ويحسب Y = X @ W^T بنواة مدمجة."""

    def __init__(self, out_dim, in_dim, bias=False, ops=None, dtype=torch.float16):
        super().__init__()
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.ops = ops
        self.stream = None
        self.r_max = None
        self._d_stream = None
        self._d_rmax = None
        if bias:
            self.bias = torch.nn.Parameter(
                torch.empty(out_dim, dtype=dtype, device="meta")
            )
        else:
            self.register_parameter("bias", None)

    def set_compressed(self, stream, r_max):
        """يربط views مضغوطة من ذاكرة .arc على الـGPU (بدون نسخ أو تخصيص أوزان fp16)."""
        self.stream = stream.detach()
        self.r_max = r_max.detach()
        self._d_stream = _cuda.as_cuda_array(self.stream)
        self._d_rmax = _cuda.as_cuda_array(self.r_max)

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_dim)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        M = x2.shape[0]
        if M == 1:
            # Decode: نواة GEMV المدمجة (بدون Scratchpad)
            out16 = torch.empty((M, self.out_dim), dtype=torch.float16, device=x.device)
            x2d = x2.detach()
            d_x = _cuda.as_cuda_array(x2d)
            d_out = _cuda.as_cuda_array(out16)
            _arc_gemv_m1[((self.out_dim + 127) // 128,), (128,)](
                self._d_stream,
                self._d_rmax,
                self.ops._d_dirs,
                d_x,
                d_out,
                self.out_dim,
                self.in_dim,
            )
        elif M >= SCRATCH_MIN_M:
            # Prefill/PPL: فك الطبقة في Scratchpad مشترك ثم الضرب بـ cuBLAS
            w = self.ops.get_scratch(self.out_dim, self.in_dim)
            self.ops.unpacker.unpack_into_f16(self.stream, self.r_max, w)
            xin = x2 if x2.dtype == torch.float16 else x2.to(torch.float16)
            out16 = torch.nn.functional.linear(xin, w)
        else:
            # 2 <= M < 16: نواة GEMM المدمجة
            out16 = torch.empty((M, self.out_dim), dtype=torch.float16, device=x.device)
            x2d = x2.detach()
            d_x = _cuda.as_cuda_array(x2d)
            d_out = _cuda.as_cuda_array(out16)
            _arc_gemm[
                ((self.out_dim + 63) // 64, (M + 31) // 32), (256,)
            ](
                self._d_stream,
                self._d_rmax,
                self.ops._d_dirs,
                d_x,
                d_out,
                M,
                self.out_dim,
                self.in_dim,
            )
        out = out16
        if self.bias is not None:
            out = out + self.bias
        if x.dtype != torch.float16:
            out = out.to(x.dtype)
        return out.reshape(orig_shape[:-1] + (self.out_dim,))
