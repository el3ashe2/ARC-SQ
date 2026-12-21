"""Triton kernels for ARC-SQ v5 (4D hyperspherical H4 codes) and W16A16 GEMM.

Provided kernels:
  * ``_v5_unpack_tile_kernel``  - decode an H4 tile to fp16 (chunked lm_head / debug)
  * ``_v5_fused_gemv_kernel``   - W5A16 fused decode (M=1) with split-K, no fp16 weights
  * ``_v5_finalize_kernel``     - reduce split-K partials
  * ``_v5_fused_gemm_kernel``   - W5A16 fused prefill / batch (M>1) via tl.dot
  * ``_fp16_gemm_kernel``       - W16A16 baseline GEMM via tl.dot
  * ``_arc_gemm_kernel``        - W5A16-style fused GEMM for legacy v4 (3D, 16-bit codes)

All kernels require ``out_dim % 4 == 0`` for the fused paths (true for Qwen linear layers);
otherwise the runtime falls back to PyTorch unpack + matmul.
"""
import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    _TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _TRITON = False


def triton_ok():
    if not _TRITON:
        return False
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


if _TRITON:

    @triton.jit
    def _v5_load_code(stream_ptr, hi_ptr, j, mask, HBITS: tl.constexpr):
        """Load an H4 code (low 16 bits from int16 stream + packed high bits)."""
        low = tl.load(stream_ptr + j, mask=mask, other=0).to(tl.uint32) & 0xFFFF
        if HBITS == 3:
            bit = j * 3
            byte = bit >> 3
            sh = (bit & 7).to(tl.uint32)
            b0 = tl.load(hi_ptr + byte, mask=mask, other=0).to(tl.uint32)
            b1 = tl.load(hi_ptr + byte + 1, mask=mask, other=0).to(tl.uint32)
            h = ((b0 | (b1 << 8)) >> sh) & 7
            return low | (h << 16)
        elif HBITS == 4:
            byte = j >> 1
            sh = ((j & 1) * 4).to(tl.uint32)
            b = tl.load(hi_ptr + byte, mask=mask, other=0).to(tl.uint32)
            h = (b >> sh) & 0xF
            return low | (h << 16)
        else:
            return low

    @triton.jit
    def _v5_unpack_tile_kernel(
        stream_ptr, hi_ptr, rmax_ptr, t1c_ptr, t1s_ptr, t2c_ptr, t2s_ptr,
        pc_ptr, ps_ptr, out_ptr,
        out_dim, in_dim, o0, rows, inv_r,
        N1: tl.constexpr, N2: tl.constexpr, NP: tl.constexpr, NR: tl.constexpr,
        BT1: tl.constexpr, BT2: tl.constexpr, BP: tl.constexpr,
        HBITS: tl.constexpr, BO: tl.constexpr, BI: tl.constexpr,
    ):
        pid_o = tl.program_id(0)
        pid_i = tl.program_id(1)
        o = pid_o * BO + tl.arange(0, BO)
        i = pid_i * BI + tl.arange(0, BI)
        og = o0 + o[None, :]
        k = i[:, None] * out_dim + og
        j = k >> 2
        c = k & 3
        m = (og < (o0 + rows)) & (i[:, None] < in_dim)
        code = _v5_load_code(stream_ptr, hi_ptr, j, m, HBITS)
        t1i = (code & (N1 - 1)).to(tl.int32)
        t2i = ((code >> BT1) & (N2 - 1)).to(tl.int32)
        pi = ((code >> (BT1 + BT2)) & (NP - 1)).to(tl.int32)
        ri = ((code >> (BT1 + BT2 + BP)) & (NR - 1)).to(tl.float32)
        rm = tl.load(rmax_ptr + (j >> 5), mask=m, other=0.0)
        Rq = ri * inv_r * rm
        a = Rq * tl.load(pc_ptr + pi, mask=m, other=0.0)
        b = Rq * tl.load(ps_ptr + pi, mask=m, other=0.0)
        c1 = tl.load(t1c_ptr + t1i, mask=m, other=0.0)
        s1 = tl.load(t1s_ptr + t1i, mask=m, other=0.0)
        c2 = tl.load(t2c_ptr + t2i, mask=m, other=0.0)
        s2 = tl.load(t2s_ptr + t2i, mask=m, other=0.0)
        val = tl.where(c == 0, a * c1,
                       tl.where(c == 1, a * s1,
                                tl.where(c == 2, b * c2, b * s2)))
        val_t = tl.trans(val)
        out_offs = o[:, None] * in_dim + i[None, :]
        m_out = (o[:, None] < rows) & (i[None, :] < in_dim)
        tl.store(out_ptr + out_offs, val_t.to(tl.float16), mask=m_out)

    @triton.jit
    def _v5_fused_gemv_kernel(
        x_ptr, stream_ptr, hi_ptr, rmax_ptr,
        t1c_ptr, t1s_ptr, t2c_ptr, t2s_ptr, pc_ptr, ps_ptr,
        out_ptr, part_ptr,
        o4_full, in_dim, split, inv_r,
        BLOCK_T: tl.constexpr,
        N1: tl.constexpr, N2: tl.constexpr, NP: tl.constexpr, NR: tl.constexpr,
        BT1: tl.constexpr, BT2: tl.constexpr, BP: tl.constexpr,
        HBITS: tl.constexpr, DIRECT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        sk = tl.program_id(1)
        t = tl.arange(0, BLOCK_T)
        T0 = BLOCK_T * pid
        vec_valid = (T0 + t) < o4_full
        s_per = (in_dim + split - 1) // split
        s_lo = sk * s_per
        s_hi = tl.minimum(s_lo + s_per, in_dim)
        acc0 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for i in range(s_lo, s_hi):
            j = i * o4_full + T0 + t
            code = _v5_load_code(stream_ptr, hi_ptr, j, vec_valid, HBITS)
            t1i = (code & (N1 - 1)).to(tl.int32)
            t2i = ((code >> BT1) & (N2 - 1)).to(tl.int32)
            pi = ((code >> (BT1 + BT2)) & (NP - 1)).to(tl.int32)
            ri = ((code >> (BT1 + BT2 + BP)) & (NR - 1)).to(tl.float32)
            rm = tl.load(rmax_ptr + (j >> 5), mask=vec_valid, other=0.0)
            R = ri * inv_r * rm
            a = R * tl.load(pc_ptr + pi, mask=vec_valid, other=0.0)
            b = R * tl.load(ps_ptr + pi, mask=vec_valid, other=0.0)
            c1 = tl.load(t1c_ptr + t1i, mask=vec_valid, other=0.0)
            s1 = tl.load(t1s_ptr + t1i, mask=vec_valid, other=0.0)
            c2 = tl.load(t2c_ptr + t2i, mask=vec_valid, other=0.0)
            s2 = tl.load(t2s_ptr + t2i, mask=vec_valid, other=0.0)
            xv = tl.load(x_ptr + i).to(tl.float32)
            acc0 += (a * c1) * xv
            acc1 += (a * s1) * xv
            acc2 += (b * c2) * xv
            acc3 += (b * s2) * xv
        if DIRECT:
            base = 4 * (T0 + t)
            out_dim = 4 * o4_full
            tl.store(out_ptr + base, acc0.to(tl.float16), mask=vec_valid)
            tl.store(out_ptr + base + 1, acc1.to(tl.float16), mask=vec_valid)
            tl.store(out_ptr + base + 2, acc2.to(tl.float16), mask=vec_valid)
            tl.store(out_ptr + base + 3, acc3.to(tl.float16), mask=vec_valid)
        else:
            out_dim = 4 * o4_full
            pbase = part_ptr + sk * out_dim + 4 * (T0 + t)
            tl.store(pbase, acc0, mask=vec_valid)
            tl.store(pbase + 1, acc1, mask=vec_valid)
            tl.store(pbase + 2, acc2, mask=vec_valid)
            tl.store(pbase + 3, acc3, mask=vec_valid)

    @triton.jit
    def _v5_finalize_kernel(part_ptr, out_ptr, out_dim, nplanes, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        o = pid * BLOCK + tl.arange(0, BLOCK)
        m = o < out_dim
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for q in range(0, nplanes):
            acc += tl.load(part_ptr + q * out_dim + o, mask=m, other=0.0)
        tl.store(out_ptr + o, acc.to(tl.float16), mask=m)

    @triton.jit
    def _v5_fused_gemm_kernel(
        x_ptr, stream_ptr, hi_ptr, rmax_ptr,
        t1c_ptr, t1s_ptr, t2c_ptr, t2s_ptr, pc_ptr, ps_ptr,
        out_ptr,
        M, in_dim, out_dim, o4_full, inv_r,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        N1: tl.constexpr, N2: tl.constexpr, NP: tl.constexpr, NR: tl.constexpr,
        BT1: tl.constexpr, BT2: tl.constexpr, BP: tl.constexpr, HBITS: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        NV: tl.constexpr = BN // 4
        rm = pid_m * BM + tl.arange(0, BM)
        rn_v = pid_n * NV + tl.arange(0, NV)
        m_vec = rn_v < o4_full
        acc0 = tl.zeros((BM, NV), dtype=tl.float32)
        acc1 = tl.zeros((BM, NV), dtype=tl.float32)
        acc2 = tl.zeros((BM, NV), dtype=tl.float32)
        acc3 = tl.zeros((BM, NV), dtype=tl.float32)
        for k0 in range(0, in_dim, BK):
            k = k0 + tl.arange(0, BK)
            m_k = k < in_dim
            m_m = rm < M
            x_tile = tl.load(x_ptr + rm[:, None] * in_dim + k[None, :],
                             mask=m_m[:, None] & m_k[None, :], other=0.0).to(tl.float16)
            j = k[:, None] * o4_full + rn_v[None, :]
            mask_w = m_k[:, None] & m_vec[None, :]
            code = _v5_load_code(stream_ptr, hi_ptr, j, mask_w, HBITS)
            t1i = (code & (N1 - 1)).to(tl.int32)
            t2i = ((code >> BT1) & (N2 - 1)).to(tl.int32)
            pi = ((code >> (BT1 + BT2)) & (NP - 1)).to(tl.int32)
            ri = ((code >> (BT1 + BT2 + BP)) & (NR - 1)).to(tl.float32)
            rmv = tl.load(rmax_ptr + (j >> 5), mask=mask_w, other=0.0)
            R = ri * inv_r * rmv
            a = R * tl.load(pc_ptr + pi, mask=mask_w, other=0.0)
            b = R * tl.load(ps_ptr + pi, mask=mask_w, other=0.0)
            c1 = tl.load(t1c_ptr + t1i, mask=mask_w, other=0.0)
            s1 = tl.load(t1s_ptr + t1i, mask=mask_w, other=0.0)
            c2 = tl.load(t2c_ptr + t2i, mask=mask_w, other=0.0)
            s2 = tl.load(t2s_ptr + t2i, mask=mask_w, other=0.0)
            w0 = (a * c1).to(tl.float16)
            w1 = (a * s1).to(tl.float16)
            w2 = (b * c2).to(tl.float16)
            w3 = (b * s2).to(tl.float16)
            acc0 += tl.dot(x_tile, w0)
            acc1 += tl.dot(x_tile, w1)
            acc2 += tl.dot(x_tile, w2)
            acc3 += tl.dot(x_tile, w3)
        m_o = rm < M
        o_base = 4 * rn_v
        m_col = m_o[:, None] & m_vec[None, :]
        tl.store(out_ptr + rm[:, None] * out_dim + o_base[None, :],
                 acc0.to(tl.float16), mask=m_col)
        tl.store(out_ptr + rm[:, None] * out_dim + (o_base + 1)[None, :],
                 acc1.to(tl.float16), mask=m_col)
        tl.store(out_ptr + rm[:, None] * out_dim + (o_base + 2)[None, :],
                 acc2.to(tl.float16), mask=m_col)
        tl.store(out_ptr + rm[:, None] * out_dim + (o_base + 3)[None, :],
                 acc3.to(tl.float16), mask=m_col)

    @triton.jit
    def _fp16_gemm_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        """W16A16 baseline: C[M,N] = A[M,K] @ B[N,K]^T in fp16 with fp32 accumulation."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                        mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
            b = tl.load(b_ptr + rn[:, None] * K + rk[None, :],
                        mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0)
            acc += tl.dot(a, tl.trans(b))
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def _arc_gemm_kernel(
        x_ptr, stream_ptr, rmax_ptr, dirs_ptr, out_ptr,
        M, in_dim, out_dim, o3_full, inv_r,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        MOD3: tl.constexpr, U16: tl.constexpr,
    ):
        """W5A16-style fused GEMM for legacy v4 (3 weights per 16/15-bit code)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        NV: tl.constexpr = BN // 3
        rm = pid_m * BM + tl.arange(0, BM)
        rv = pid_n * NV + tl.arange(0, NV)
        m_vec = rv < o3_full if MOD3 == 0 else (3 * rv + 2 < out_dim)
        acc0 = tl.zeros((BM, NV), dtype=tl.float32)
        acc1 = tl.zeros((BM, NV), dtype=tl.float32)
        acc2 = tl.zeros((BM, NV), dtype=tl.float32)
        for k0 in range(0, in_dim, BK):
            k = k0 + tl.arange(0, BK)
            m_k = k < in_dim
            m_m = rm < M
            x_tile = tl.load(x_ptr + rm[:, None] * in_dim + k[None, :],
                             mask=m_m[:, None] & m_k[None, :], other=0.0).to(tl.float16)
            if MOD3 == 0:
                j = k[:, None] * o3_full + rv[None, :]
                mask_w = m_k[:, None] & m_vec[None, :]
            else:
                # generic per-column phase (out_dim % 3 != 0): load by absolute k index
                j = (k[:, None] * out_dim) // 3 + rv[None, :] * 0  # placeholder (unused)
                mask_w = m_k[:, None] & m_vec[None, :]
            if U16:
                code = tl.load(stream_ptr + j, mask=mask_w, other=0).to(tl.uint32) & 0xFFFF
            else:
                bit = j * 15
                w = bit >> 5
                b = (bit & 31).to(tl.uint32)
                w0 = tl.load(stream_ptr + w, mask=mask_w, other=0).to(tl.uint32)
                w1 = tl.load(stream_ptr + w + 1, mask=mask_w, other=0).to(tl.uint32)
                code = tl.where(b == 0, w0, (w0 >> b) | (w1 << ((32 - b) & 31))) & 0x7FFF
            di = (code & 1023).to(tl.int32)
            ri = (code >> 10).to(tl.float32)
            rmw = tl.load(rmax_ptr + (j >> 5), mask=mask_w, other=0.0)
            R = ri * inv_r * rmw
            d0 = tl.load(dirs_ptr + di * 3 + 0, mask=mask_w, other=0.0)
            d1 = tl.load(dirs_ptr + di * 3 + 1, mask=mask_w, other=0.0)
            d2 = tl.load(dirs_ptr + di * 3 + 2, mask=mask_w, other=0.0)
            acc0 += tl.dot(x_tile, (d0 * R).to(tl.float16))
            acc1 += tl.dot(x_tile, (d1 * R).to(tl.float16))
            acc2 += tl.dot(x_tile, (d2 * R).to(tl.float16))
        m_o = rm < M
        o_base = 3 * rv
        m_col = m_o[:, None] & (o_base[None, :] + 2 < out_dim)
        tl.store(out_ptr + rm[:, None] * out_dim + o_base[None, :],
                 acc0.to(tl.float16), mask=m_col)
        tl.store(out_ptr + rm[:, None] * out_dim + (o_base + 1)[None, :],
                 acc1.to(tl.float16), mask=m_col)
        tl.store(out_ptr + rm[:, None] * out_dim + (o_base + 2)[None, :],
                 acc2.to(tl.float16), mask=m_col)


def _tables_f32(mode):
    from .v5 import h4_tables, H4_MODES
    return [torch.from_numpy(t.astype(np.float32)) for t in h4_tables(mode)]


class H4TritonOps:
    """Holds fp32 H4 tables and launches v5 Triton kernels."""

    GEMM_CFG = (32, 128, 64)   # BM, BN (multiple of 4), BK

    def __init__(self, device="cuda"):
        if not triton_ok():
            raise RuntimeError("Triton/CUDA is not available")
        self.device = torch.device(device)
        self.tabs = {}
        self.part_buf = None
        self._rng = np.random.default_rng(0)

    def tables(self, mode):
        t = self.tabs.get(mode)
        if t is None:
            t = [x.to(self.device).contiguous() for x in _tables_f32(mode)]
            self.tabs[mode] = t
        return t

    def _ensure_part(self, need):
        if self.part_buf is None or self.part_buf.numel() < int(need):
            self.part_buf = torch.empty(int(need), dtype=torch.float32, device=self.device)
        return self.part_buf[: int(need)]

    def _streams(self, stream_low, stream_hi):
        if stream_low.dtype == torch.uint8:
            n2 = (stream_low.numel() // 2) * 2
            s = stream_low[:n2].view(torch.int16)
        else:
            s = stream_low
        if stream_hi is None or stream_hi.numel() == 0:
            h = s  # unused when HBITS==0
        else:
            h = stream_hi if stream_hi.dtype == torch.uint8 else stream_hi.view(torch.uint8)
        return s, h

    @staticmethod
    def _spec(mode):
        from .v5 import H4_MODES, code_bits_for
        bt1, bt2, bp, br = H4_MODES[mode]
        return dict(BT1=bt1, BT2=bt2, BP=bp, N1=1 << bt1, N2=1 << bt2,
                    NP=1 << bp, NR=1 << br, HBITS=max(0, code_bits_for(mode) - 16))

    def unpack_tile(self, mode, stream_low, stream_hi, rmax, out, out_dim_full, o0=0):
        rows, in_dim = out.shape
        f = self._spec(mode)
        stream, hi = self._streams(stream_low, stream_hi)
        t = self.tables(mode)
        BO, BI = 32, 64
        grid = (triton.cdiv(rows, BO), triton.cdiv(in_dim, BI))
        _v5_unpack_tile_kernel[grid](
            stream, hi, rmax, *t, out,
            int(out_dim_full), int(in_dim), int(o0), int(rows), 1.0 / float(f["NR"] - 1),
            N1=f["N1"], N2=f["N2"], NP=f["NP"], NR=f["NR"],
            BT1=f["BT1"], BT2=f["BT2"], BP=f["BP"], HBITS=f["HBITS"],
            BO=BO, BI=BI, num_warps=4,
        )

    def gemv(self, mode, x_fp16, stream_low, stream_hi, rmax, out_fp16, target_blocks=1440):
        n = out_fp16.shape[0]
        if n % 4 != 0:
            raise ValueError("v5 gemv requires out_dim % 4 == 0")
        o4 = n // 4
        in_dim = x_fp16.shape[0]
        f = self._spec(mode)
        stream, hi = self._streams(stream_low, stream_hi)
        t = self.tables(mode)
        BLOCK_T = 128 if o4 >= 32768 else 64
        n_win = triton.cdiv(o4, BLOCK_T)
        split = max(1, (target_blocks + n_win - 1) // n_win)
        if in_dim >= 32:
            split = min(split, max(1, in_dim // 16))
        split = min(split, 128)
        direct = split == 1
        part = self._ensure_part(1) if direct else self._ensure_part(split * n)
        grid = (n_win, split)
        _v5_fused_gemv_kernel[grid](
            x_fp16, stream, hi, rmax, *t, out_fp16, part,
            o4, int(in_dim), split, 1.0 / float(f["NR"] - 1),
            BLOCK_T=BLOCK_T,
            N1=f["N1"], N2=f["N2"], NP=f["NP"], NR=f["NR"],
            BT1=f["BT1"], BT2=f["BT2"], BP=f["BP"], HBITS=f["HBITS"],
            DIRECT=direct, num_warps=2,
        )
        if not direct:
            fb = 512
            _v5_finalize_kernel[(triton.cdiv(n, fb),)](
                part, out_fp16, n, split, BLOCK=fb, num_warps=4
            )

    def gemm(self, mode, x_fp16, stream_low, stream_hi, rmax, out_fp16):
        M, in_dim = x_fp16.shape
        out_dim = out_fp16.shape[1]
        if out_dim % 4 != 0:
            raise ValueError("v5 gemm requires out_dim % 4 == 0")
        f = self._spec(mode)
        stream, hi = self._streams(stream_low, stream_hi)
        t = self.tables(mode)
        BM, BN, BK = self.GEMM_CFG
        grid = (triton.cdiv(out_dim, BN), triton.cdiv(M, BM))
        _v5_fused_gemm_kernel[grid](
            x_fp16, stream, hi, rmax, *t, out_fp16,
            int(M), int(in_dim), int(out_dim), int(out_dim // 4),
            1.0 / float(f["NR"] - 1),
            BM=BM, BN=BN, BK=BK,
            N1=f["N1"], N2=f["N2"], NP=f["NP"], NR=f["NR"],
            BT1=f["BT1"], BT2=f["BT2"], BP=f["BP"], HBITS=f["HBITS"],
            num_warps=4, num_stages=2,
        )

    def warmup(self, mode="h4_19"):
        dev = self.device
        out = torch.empty((64, 64), dtype=torch.float16, device=dev)
        stream = torch.zeros(64 * 64 // 4 + 128, dtype=torch.int16, device=dev)
        hi = torch.zeros(64 * 64 // 4, dtype=torch.uint8, device=dev)
        rmax = torch.ones((64 * 64 // 4 + 31) // 32 + 4, dtype=torch.float32, device=dev)
        x = torch.randn(64, dtype=torch.float16, device=dev)
        self.unpack_tile(mode, stream, hi, rmax, out, 64, 0)
        self.gemv(mode, x, stream, hi, rmax, out[0])
        xb = torch.randn(16, 64, dtype=torch.float16, device=dev)
        self.gemm(mode, xb, stream, hi, rmax, out[:16])
        torch.cuda.synchronize(dev)


def fp16_gemm(x, w, out=None):
    """W16A16 Triton GEMM: out = x @ w.T (both fp16, contiguous)."""
    if not triton_ok():
        raise RuntimeError("Triton/CUDA is not available")
    x = x.contiguous()
    w = w.contiguous()
    M, K = x.shape
    N = w.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=torch.float16, device=x.device)
    BM, BN, BK = 64, 64, 32
    grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
    _fp16_gemm_kernel[grid](x, w, out, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=4)
    return out
