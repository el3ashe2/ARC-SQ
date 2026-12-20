"""فك arc_t5r5 على CUDA باستخدام OpenAI Triton (يعمل فوق CUDA 13 بدون numba/libnvvm).

نفس معادلات arc_t5r5:
  - كل متجه 3 أوزان -> كود 15 بت (arc 5 + theta 5 + r 5) بتتابع 15 بت/متجه.
  - جدول الاتجاهات 1024×3 (12KB) + سقف r_max لكل 32 متجهاً (96 وزناً).
  - المصفوفة الخطية W[out_dim, in_dim] مخزنة عمودياً: k = o + i*out_dim.

النواة تكتب مباشرة C-contiguous fp16 داخل out (rows, in_dim) مع دعم بداية صف o0
(مفيدة لفك lm_head على شكل شرائح صفوف لتوفير VRAM).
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
    """True إذا كان Triton مثبتاً وCUDA متاحاً."""
    if not _TRITON:
        return False
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


if _TRITON:

    @triton.jit
    def _arc_unpack_tile_kernel(
        stream_ptr, rmax_ptr, dirs_ptr, out_ptr,
        out_dim, in_dim, o0, rows, inv_r,
        BO: tl.constexpr, BI: tl.constexpr, U16: tl.constexpr,
    ):
        # بلاطة إخراج (rows×in_dim) بترتيب (BI, BO) للقراءة المتصلة من stream ثم trans للكتابة المتصلة
        pid_o = tl.program_id(0)
        pid_i = tl.program_id(1)
        o = pid_o * BO + tl.arange(0, BO)          # (BO,)
        i = pid_i * BI + tl.arange(0, BI)          # (BI,)
        og = o0 + o[None, :]                       # (1, BO)
        # int64: lm_head (248320×4096) يتجاوز 2^31 بت بعد الضرب في 15
        k = i[:, None].to(tl.int64) * out_dim + og
        j = k // 3
        c = k - 3 * j
        m = (og < (o0 + rows)) & (i[:, None] < in_dim)
        if U16:
            code = tl.load(stream_ptr + j, mask=m, other=0).to(tl.uint32) & 0xFFFF
        else:
            bit = j * 15
            byte = bit >> 3
            shift = (bit & 7).to(tl.uint32)
            b0 = tl.load(stream_ptr + byte, mask=m, other=0).to(tl.uint32)
            b1 = tl.load(stream_ptr + byte + 1, mask=m, other=0).to(tl.uint32)
            b2 = tl.load(stream_ptr + byte + 2, mask=m, other=0).to(tl.uint32)
            b3 = tl.load(stream_ptr + byte + 3, mask=m, other=0).to(tl.uint32)
            v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            code = (v >> shift) & 0x7FFF
        di = (code & 1023).to(tl.int32)
        ri = (code >> 10).to(tl.float32)
        d = tl.load(dirs_ptr + di * 3 + c, mask=m, other=0.0)
        rmax = tl.load(rmax_ptr + (j >> 5), mask=m, other=0.0)
        val = d * (ri * inv_r * rmax)
        val_t = tl.trans(val)                      # (BO, BI)
        out_offs = o[:, None] * in_dim + i[None, :]
        m_out = (o[:, None] < rows) & (i[None, :] < in_dim)
        tl.store(out_ptr + out_offs, val_t.to(tl.float16), mask=m_out)

    @triton.jit
    def _arc_fused_gemv_kernel(
        x_ptr, stream_ptr, rmax_ptr, dirs_ptr, out_ptr,
        out_dim, in_dim, o0, n_rows, inv_r,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, WIDE: tl.constexpr, U16: tl.constexpr,
    ):
        """Fused unpack+GEMV للـ decode (صف واحد M=1): يفك البلاطة في السجلات ويضربها في x
        ويجمع في fp32 بدون كتابة الأوزان المفكوكة في الذاكرة وبدون atomic_add."""
        pid = tl.program_id(0)
        ol = pid * BLOCK_N + tl.arange(0, BLOCK_N)      # صفوف محلية داخل الشريحة
        m_o = ol < n_rows
        og = o0 + ol                                     # صفوف عالمية داخل المصفوفة الكاملة
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for i0 in range(0, in_dim, BLOCK_K):
            i = i0 + tl.arange(0, BLOCK_K)
            m_i = i < in_dim
            if WIDE:
                k = i[:, None].to(tl.int64) * out_dim + og[None, :]
            else:
                k = i[:, None] * out_dim + og[None, :]
            j = k // 3
            c = k - 3 * j
            mask = m_i[:, None] & m_o[None, :]
            if U16:
                code = tl.load(stream_ptr + j, mask=mask, other=0).to(tl.uint32) & 0xFFFF
            else:
                bit = j * 15
                byte = bit >> 3
                shift = (bit & 7).to(tl.uint32)
                b0 = tl.load(stream_ptr + byte, mask=mask, other=0).to(tl.uint32)
                b1 = tl.load(stream_ptr + byte + 1, mask=mask, other=0).to(tl.uint32)
                b2 = tl.load(stream_ptr + byte + 2, mask=mask, other=0).to(tl.uint32)
                b3 = tl.load(stream_ptr + byte + 3, mask=mask, other=0).to(tl.uint32)
                v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                code = (v >> shift) & 0x7FFF
            di = (code & 1023).to(tl.int32)
            ri = (code >> 10).to(tl.float32)
            d = tl.load(dirs_ptr + di * 3 + c, mask=mask, other=0.0)
            rmax = tl.load(rmax_ptr + (j >> 5), mask=mask, other=0.0)
            val = d * (ri * inv_r * rmax)
            xv = tl.load(x_ptr + i, mask=m_i, other=0.0).to(tl.float32)
            acc += tl.sum(val * xv[:, None], axis=0)
        tl.store(out_ptr + ol, acc.to(tl.float16), mask=m_o)

    @triton.jit
    def _arc_fused_gemv_vec_kernel(
        x_ptr, stream_ptr, rmax_ptr, dirs64_ptr, out_ptr, part_ptr,
        out_dim, in_dim, n_rows,
        BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr,
        WIDE: tl.constexpr, MOD3: tl.constexpr,
    ):
        """Fused unpack+GEMV بفك على مستوى المتجه (3 أوزان لكل كود 15-بت).

        لكل صنف طور p = (i*out_dim)%3 تُزاح نافذة الأعمدة بمقدار -p لتصبح حدود المتجهات
        محاذية: عمود o = 3*T0 - p + 3t + ch يأخذ المكوّن ch من المتجه j = J_i + T0 + t.
        ثلاث نوافذ طور تُكتب في part_ptr (3×out_dim) ثم تُجمع بنواة reduce.
        عند MOD3==0 (out_dim يقبل القسمة على 3) يوجد طور واحد ويُكتب الناتج fp16 مباشرة.
        """
        pid = tl.program_id(0)
        p = tl.program_id(1)
        if MOD3 == 0:
            r0 = 0
            stride = 1
        else:
            r0 = p if MOD3 == 1 else (2 * p) % 3
            stride = 3
        t = tl.arange(0, BLOCK_V)
        T0 = BLOCK_V * pid
        o_base = 3 * T0 - p + 3 * t
        vec_valid = (o_base + 2 >= 0) & (o_base < n_rows)
        acc0 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        s_max = (in_dim - r0 + stride - 1) // stride
        for s0 in range(0, s_max, BLOCK_K):
            s = s0 + tl.arange(0, BLOCK_K)
            i = r0 + stride * s
            m_i = i < in_dim
            if WIDE:
                j = (i[:, None].to(tl.int64) * out_dim - p) // 3 + T0 + t[None, :]
            else:
                j = (i[:, None] * out_dim - p) // 3 + T0 + t[None, :]
            bit = j * 15
            byte = bit >> 3
            shift = (bit & 7).to(tl.uint32)
            mask = m_i[:, None] & vec_valid[None, :]
            b0 = tl.load(stream_ptr + byte, mask=mask, other=0).to(tl.uint32)
            b1 = tl.load(stream_ptr + byte + 1, mask=mask, other=0).to(tl.uint32)
            b2 = tl.load(stream_ptr + byte + 2, mask=mask, other=0).to(tl.uint32)
            b3 = tl.load(stream_ptr + byte + 3, mask=mask, other=0).to(tl.uint32)
            v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            code = (v >> shift) & 0x7FFF
            di = (code & 1023).to(tl.int32)
            ri = (code >> 10).to(tl.float32) * 0.03225806451612903
            u = tl.load(dirs64_ptr + di, mask=mask, other=0)
            d0 = tl.cast((u & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True).to(tl.float32)
            d1 = tl.cast(((u >> 16) & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True).to(tl.float32)
            d2 = tl.cast(((u >> 32) & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True).to(tl.float32)
            rm = tl.load(rmax_ptr + (j >> 5), mask=mask, other=0.0)
            xv = tl.load(x_ptr + i, mask=m_i, other=0.0).to(tl.float32)
            sc = ri * rm * xv[:, None]
            acc0 += tl.sum(d0 * sc, axis=0)
            acc1 += tl.sum(d1 * sc, axis=0)
            acc2 += tl.sum(d2 * sc, axis=0)
        m0 = (o_base >= 0) & (o_base < n_rows)
        m1 = (o_base + 1 >= 0) & (o_base + 1 < n_rows)
        m2 = (o_base + 2 >= 0) & (o_base + 2 < n_rows)
        if MOD3 == 0:
            tl.store(out_ptr + o_base, acc0.to(tl.float16), mask=m0)
            tl.store(out_ptr + o_base + 1, acc1.to(tl.float16), mask=m1)
            tl.store(out_ptr + o_base + 2, acc2.to(tl.float16), mask=m2)
        else:
            pbase = part_ptr + p * out_dim
            tl.store(pbase + o_base, acc0, mask=m0)
            tl.store(pbase + o_base + 1, acc1, mask=m1)
            tl.store(pbase + o_base + 2, acc2, mask=m2)

    @triton.jit
    def _arc_reduce3_kernel(part_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        o = pid * BLOCK + tl.arange(0, BLOCK)
        m = o < n
        v = tl.load(part_ptr + o, mask=m, other=0.0)
        v += tl.load(part_ptr + n + o, mask=m, other=0.0)
        v += tl.load(part_ptr + 2 * n + o, mask=m, other=0.0)
        tl.store(out_ptr + o, v.to(tl.float16), mask=m)


    @triton.jit
    def _arc_fused_gemv_splitk_kernel(
        x_ptr, stream_ptr, rmax_ptr, phi_ptr, th_ptr, out_ptr, part_ptr,
        out_dim, o3, in_dim, n_rows, split, inv_r,
        BLOCK_T: tl.constexpr, MOD3: tl.constexpr, WIDE: tl.constexpr,
        U16: tl.constexpr, DIRECT: tl.constexpr,
    ):
        """Fused unpack+GEMV للـ decode (M=1) بتقسيم K على البلوكات (split-K) وتقليل سجلات.

        كل عنصر في البلوك = ثلاثي أعمدة (3 قنوات من نفس الكود). لا يوجد tl.sum داخل الحلقة:
        كل خيط يجمع 3 قيم fp32 في سجلاته عبر مدى صفوف i المخصص لبلوكه. النتيجة النهائية إما
        تُكتب fp16 مباشرة (DIRECT: mod3==0 و split==1) أو إلى part fp32 ثم _arc_finalize_kernel.

        جداول الاتجاهات مقسّمة إلى جدولين صغيرين (phi: 32 مدخلاً، theta: 32 مدخلاً) بحجم 128 بايت
        لكل منهما حتى يبقى الـ gather داخل سطر كاش واحد بدل 1024 مدخلاً عشوائية (8KB).
        """
        pid = tl.program_id(0)
        p = tl.program_id(1)
        sk = tl.program_id(2)
        if MOD3 == 0:
            r0 = 0
            stride = 1
            c0 = 0
            bcoef = 0
        elif MOD3 == 1:
            r0 = p
            stride = 3
            c0 = 0
            bcoef = 1
        else:
            r0 = (2 * p) % 3
            stride = 3
            c0 = (2 * r0 - p) // 3
            bcoef = 2
        t = tl.arange(0, BLOCK_T)
        T0 = BLOCK_T * pid
        o_base = 3 * T0 - p + 3 * t
        vec_valid = (o_base + 2 >= 0) & (o_base < n_rows)
        s_max = (in_dim - r0 + stride - 1) // stride
        s_per = (s_max + split - 1) // split
        s_lo = sk * s_per
        s_hi = tl.minimum(s_lo + s_per, s_max)
        acc0 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for s in range(s_lo, s_hi):
            i = r0 + stride * s
            # j = (i*out_dim - p)//3 + T0 + t بدون أي قسمة (out_dim = 3*o3 + MOD3)
            j = i * o3 + (c0 + bcoef * s) + T0 + t
            if U16:
                code = tl.load(stream_ptr + j, mask=vec_valid, other=0).to(tl.uint32) & 0xFFFF
            else:
                if WIDE:
                    bit = j.to(tl.int64) * 15
                else:
                    bit = j * 15
                w = (bit >> 5).to(tl.int32)
                b = (bit & 31).to(tl.uint32)
                w0 = tl.load(stream_ptr + w, mask=vec_valid, other=0).to(tl.uint32)
                w1 = tl.load(stream_ptr + w + 1, mask=vec_valid, other=0).to(tl.uint32)
                code = tl.where(b == 0, w0, (w0 >> b) | (w1 << ((32 - b) & 31))) & 0x7FFF
            di = code & 1023
            pp = tl.load(phi_ptr + (di & 31), mask=vec_valid, other=0)
            tt = tl.load(th_ptr + (di >> 5), mask=vec_valid, other=0)
            sphi = tl.cast((pp & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True).to(tl.float32)
            cphi = tl.cast(((pp >> 16) & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True).to(tl.float32)
            ct = tl.cast((tt & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True).to(tl.float32)
            st = tl.cast(((tt >> 16) & 0xFFFF).to(tl.uint16), tl.float16, bitcast=True).to(tl.float32)
            ri = (code >> 10).to(tl.float32) * inv_r
            rm = tl.load(rmax_ptr + (j >> 5), mask=vec_valid, other=0.0)
            xv = tl.load(x_ptr + i).to(tl.float32)
            sc = ri * rm * xv
            acc0 += ct * sphi * sc
            acc1 += st * sphi * sc
            acc2 += cphi * sc
        m0 = (o_base >= 0) & (o_base < n_rows)
        m1 = (o_base + 1 >= 0) & (o_base + 1 < n_rows)
        m2 = (o_base + 2 >= 0) & (o_base + 2 < n_rows)
        if DIRECT:
            tl.store(out_ptr + o_base, acc0.to(tl.float16), mask=m0)
            tl.store(out_ptr + o_base + 1, acc1.to(tl.float16), mask=m1)
            tl.store(out_ptr + o_base + 2, acc2.to(tl.float16), mask=m2)
        else:
            plane = p * split + sk
            pbase = part_ptr + plane * out_dim
            tl.store(pbase + o_base, acc0.to(tl.float16), mask=m0)
            tl.store(pbase + o_base + 1, acc1.to(tl.float16), mask=m1)
            tl.store(pbase + o_base + 2, acc2.to(tl.float16), mask=m2)

    @triton.jit
    def _arc_finalize_kernel(part_ptr, out_ptr, n_rows, nplanes, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        o = pid * BLOCK + tl.arange(0, BLOCK)
        m = o < n_rows
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for q in range(0, nplanes):
            acc += tl.load(part_ptr + q * n_rows + o, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + o, acc.to(tl.float16), mask=m)

    @triton.jit
    def _arc_unpack_tile_kernel_f32(
        stream_ptr, rmax_ptr, dirs_ptr, out_ptr,
        out_dim, in_dim, o0, rows, inv_r,
        BO: tl.constexpr, BI: tl.constexpr, U16: tl.constexpr,
    ):
        pid_o = tl.program_id(0)
        pid_i = tl.program_id(1)
        o = pid_o * BO + tl.arange(0, BO)
        i = pid_i * BI + tl.arange(0, BI)
        og = o0 + o[None, :]
        k = i[:, None].to(tl.int64) * out_dim + og
        j = k // 3
        c = k - 3 * j
        m = (og < (o0 + rows)) & (i[:, None] < in_dim)
        if U16:
            code = tl.load(stream_ptr + j, mask=m, other=0).to(tl.uint32) & 0xFFFF
        else:
            bit = j * 15
            byte = bit >> 3
            shift = (bit & 7).to(tl.uint32)
            b0 = tl.load(stream_ptr + byte, mask=m, other=0).to(tl.uint32)
            b1 = tl.load(stream_ptr + byte + 1, mask=m, other=0).to(tl.uint32)
            b2 = tl.load(stream_ptr + byte + 2, mask=m, other=0).to(tl.uint32)
            b3 = tl.load(stream_ptr + byte + 3, mask=m, other=0).to(tl.uint32)
            v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            code = (v >> shift) & 0x7FFF
        di = (code & 1023).to(tl.int32)
        ri = (code >> 10).to(tl.float32)
        d = tl.load(dirs_ptr + di * 3 + c, mask=m, other=0.0)
        rmax = tl.load(rmax_ptr + (j >> 5), mask=m, other=0.0)
        val = d * (ri * inv_r * rmax)
        val_t = tl.trans(val)
        out_offs = o[:, None] * in_dim + i[None, :]
        m_out = (o[:, None] < rows) & (i[None, :] < in_dim)
        tl.store(out_ptr + out_offs, val_t, mask=m_out)


BO = 32
BI = 64


class TritonArcUnpacker:
    """فك arc_t5r5 بنواة Triton: نفس واجهة ArcGpuUnpacker/TorchArcUnpacker."""

    def __init__(self, dir_table, device="cuda"):
        if not triton_ok():
            raise RuntimeError("Triton/CUDA is not available")
        self.device = torch.device(device)
        dt = np.ascontiguousarray(dir_table, dtype=np.float32)
        self.dirs = torch.from_numpy(dt).to(self.device)
        # جدول الاتجاهات مضغوط: 3 مكونات fp16 داخل uint64 واحد (8 بايت/اتجاه)
        dt16 = dt.astype(np.float16).view(np.uint16)
        p64 = (dt16[:, 0].astype(np.uint64)
               | (dt16[:, 1].astype(np.uint64) << np.uint64(16))
               | (dt16[:, 2].astype(np.uint64) << np.uint64(32)))
        self.dirs64 = torch.from_numpy(p64.astype(np.int64)).to(self.device)

        # جداول صغيرة: phi (32 مدخل: sphi,cphi) و theta (32 مدخل: cos,sin) بحجم 128 بايت لكل منها
        # تُشتق من dir_table نفسها (dir[theta*32+arc] = [cos(th)*sphi, sin(th)*sphi, cphi])
        cphi = dt[:32, 2].astype(np.float32)
        sphi = np.sqrt(np.maximum(0.0, 1.0 - cphi * cphi)).astype(np.float32)
        a0 = int(np.argmax(sphi))
        denom = max(float(sphi[a0]), 1e-12)
        grid2 = dt.reshape(32, 32, 3)
        ct = (grid2[:, a0, 0] / denom).astype(np.float32)
        st = (grid2[:, a0, 1] / denom).astype(np.float32)
        rec = np.stack(
            [ct[:, None] * sphi[None, :],
             st[:, None] * sphi[None, :],
             np.broadcast_to(cphi[None, :], (32, 32))],
            axis=-1,
        ).reshape(1024, 3)
        self.smalltab_ok = bool(np.max(np.abs(rec - dt)) < 2e-3)

        def _pack2(a, b):
            a16 = a.astype(np.float16).view(np.uint16).astype(np.uint32)
            b16 = b.astype(np.float16).view(np.uint16).astype(np.uint32)
            return (a16 | (b16 << 16)).astype(np.int32)

        self.phi32 = torch.from_numpy(_pack2(sphi, cphi)).to(self.device)
        self.th32 = torch.from_numpy(_pack2(ct, st)).to(self.device)
        self.part_buf = None
        self.r_bits = 5
        self.inv_r = 1.0 / 31.0

    # ---------- أدوات مساعدة ----------
    def _get_part(self, need):
        # fp16: يخفض حركة الذاكرة للنصف (كتابة/قراءة الجزئيات) بدقة كافية (كل جزء مجموع جزئي)
        if self.part_buf is None or self.part_buf.numel() < int(need):
            self.part_buf = torch.empty(int(need), dtype=torch.float16, device=self.device)
        return self.part_buf[: int(need)]

    @staticmethod
    def _stream_arg(stream_t, code_bits):
        """لنواة splitk: 15-بت تُقرأ ككلمات uint32، 16-بت كـ int16."""
        u16 = int(code_bits) == 16
        if stream_t.dtype != torch.uint8:
            return stream_t, u16
        if u16:
            n2 = (stream_t.numel() // 2) * 2
            return stream_t[:n2].view(torch.int16), True
        n4 = (stream_t.numel() // 4) * 4
        return stream_t[:n4].view(torch.int32), False

    @staticmethod
    def _stream_tile_arg(stream_t, code_bits):
        """نوى البلاطة/العناصر: 15-بت تُقرأ بايتاً بايتاً (uint8)، 16-بت كـ int16."""
        u16 = int(code_bits) == 16
        if u16 and stream_t.dtype == torch.uint8:
            n2 = (stream_t.numel() // 2) * 2
            return stream_t[:n2].view(torch.int16), True
        return stream_t, False

    # ---------- فك بلاطة (prefill / lm_head الشرائحي) ----------
    def unpack_into_f16_tile(self, stream_t, r_max_t, out, out_dim_full, o0=0, code_bits=15):
        """يفك الصفوف [o0, o0+rows) من مصفوفة (out_dim_full, in_dim) داخل out (rows, in_dim) fp16."""
        rows, in_dim = out.shape
        stream_arg, u16 = self._stream_tile_arg(stream_t, code_bits)
        grid = (triton.cdiv(rows, BO), triton.cdiv(in_dim, BI))
        _arc_unpack_tile_kernel[grid](
            stream_arg, r_max_t, self.dirs, out,
            int(out_dim_full), int(in_dim), int(o0), int(rows), self.inv_r,
            BO=BO, BI=BI, U16=u16, num_warps=4,
        )

    # ---------- Fused GEMV (عنصر بعنصر — يُستخدم لشرائح lm_head عند M==1) ----------
    GEMV_CFG = (64, 16, 4)

    def fused_gemv(self, x_t, stream_t, r_max_t, out_t, out_dim_full, o0=0, code_bits=15):
        """يحسب out_t[rows] = W[o0:o0+rows, :] @ x_t (x_t fp16 [in_dim]) بنواة مدمجة."""
        n_rows = out_t.shape[0]
        in_dim = x_t.shape[0]
        bn, bk, nw = self.GEMV_CFG
        stream_arg, u16 = self._stream_tile_arg(stream_t, code_bits)
        grid = (triton.cdiv(n_rows, bn),)
        wide = (int(out_dim_full) * int(in_dim) * 5) > (2 ** 31 - 1)
        _arc_fused_gemv_kernel[grid](
            x_t, stream_arg, r_max_t, self.dirs, out_t,
            int(out_dim_full), int(in_dim), int(o0), int(n_rows), self.inv_r,
            BLOCK_N=bn, BLOCK_K=bk, WIDE=wide, U16=u16, num_warps=nw,
        )

    # ---------- Fused GEMV المتجهي (split-K + جداول صغيرة) ----------
    # (BLOCK_T, num_warps, target_blocks) — معايَرة على 9B/0.8B مع CUDA Graph
    VEC_CFG = (256, 2, 1440)
    VEC_CFG_BIG = (256, 2, 1440)

    def _plan_vec(self, n_rows, in_dim, out_dim_full, bt, target):
        mod3 = int(out_dim_full) % 3
        n_win = triton.cdiv(n_rows + 2, 3 * bt)
        n_phase = 1 if mod3 == 0 else 3
        base = n_win * n_phase
        stride = 1 if mod3 == 0 else 3
        s_max = (in_dim + stride - 1) // stride
        split = max(1, (target + base - 1) // base)
        if s_max >= 32:
            split = min(split, max(1, s_max // 16))
        split = min(split, 128)
        return n_win, n_phase, split, mod3

    def fused_gemv_vec(self, x_t, stream_t, r_max_t, out_t, out_dim_full,
                       part_buf=None, code_bits=15):
        """GEMV مدمج بفك على مستوى المتجه (3 أوزان/كود) للـ decode (M=1).

        يدعم out_dim بأي باقٍ mod 3، وstream 15-بت أو 16-بت.
        """
        if not self.smalltab_ok:
            return self._fused_gemv_vec_legacy(x_t, stream_t, r_max_t, out_t,
                                               out_dim_full, part_buf)
        n = out_t.shape[0]
        in_dim = x_t.shape[0]
        bt, nw, target = self.VEC_CFG_BIG if n >= 32768 else self.VEC_CFG
        n_win, n_phase, split, mod3 = self._plan_vec(n, in_dim, out_dim_full, bt, target)
        o3 = int(out_dim_full) // 3
        direct = (mod3 == 0 and split == 1)
        stream_arg, u16 = self._stream_arg(stream_t, code_bits)
        if direct:
            part = self._get_part(1)
        else:
            part = self._get_part(n_phase * split * n)
        wide = (int(out_dim_full) * int(in_dim) * 5) > (2 ** 31 - 1)
        grid = (n_win, n_phase, split)
        _arc_fused_gemv_splitk_kernel[grid](
            x_t, stream_arg, r_max_t, self.phi32, self.th32, out_t, part,
            int(out_dim_full), o3, int(in_dim), int(n), int(split), self.inv_r,
            BLOCK_T=bt, MOD3=mod3, WIDE=wide, U16=u16, DIRECT=direct, num_warps=nw,
        )
        if not direct:
            nplanes = n_phase * split
            fb = 128 if n <= 16384 else 512
            g2 = (triton.cdiv(n, fb),)
            _arc_finalize_kernel[g2](part, out_t, int(n), int(nplanes), BLOCK=fb, num_warps=4)

    def _fused_gemv_vec_legacy(self, x_t, stream_t, r_max_t, out_t, out_dim_full, part_buf):
        """النسخة القديمة (3 أطوار + reduce3) — احتياط فقط إن لم تصلح الجداول الصغيرة."""
        n = out_t.shape[0]
        in_dim = x_t.shape[0]
        mod3 = int(out_dim_full) % 3
        if part_buf is None or part_buf.dtype != torch.float32 or part_buf.numel() < 3 * int(out_dim_full):
            part_buf = torch.empty(3 * int(out_dim_full), dtype=torch.float32, device=self.device)
        bv, bk, nw = 64, 64, 8
        n_win = triton.cdiv(n + 2, 3 * bv)
        grid = (n_win, 1 if mod3 == 0 else 3)
        wide = (int(out_dim_full) * int(in_dim) * 5) > (2 ** 31 - 1)
        _arc_fused_gemv_vec_kernel[grid](
            x_t, stream_t, r_max_t, self.dirs64, out_t, part_buf,
            int(out_dim_full), int(in_dim), int(n),
            BLOCK_V=bv, BLOCK_K=bk, WIDE=wide, MOD3=mod3, num_warps=nw,
        )
        if mod3 != 0:
            g2 = (triton.cdiv(n, 1024),)
            _arc_reduce3_kernel[g2](part_buf, out_t, int(n), BLOCK=1024, num_warps=4)

    def unpack_into_f16(self, stream_t, r_max_t, out, code_bits=15):
        out_dim, in_dim = out.shape
        self.unpack_into_f16_tile(stream_t, r_max_t, out, out_dim, 0, code_bits=code_bits)

    def unpack_into_f32(self, stream_t, r_max_t, out, code_bits=15):
        out_dim, in_dim = out.shape
        stream_arg, u16 = self._stream_tile_arg(stream_t, code_bits)
        grid = (triton.cdiv(out_dim, BO), triton.cdiv(in_dim, BI))
        _arc_unpack_tile_kernel_f32[grid](
            stream_arg, r_max_t, self.dirs, out,
            int(out_dim), int(in_dim), 0, int(out_dim), self.inv_r,
            BO=BO, BI=BI, U16=u16, num_warps=4,
        )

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
        }

    def unpack_f16_dev(self, g):
        out_dim, in_dim = g["shape"]
        out = torch.empty((out_dim, in_dim), dtype=torch.float16, device=self.device)
        self.unpack_into_f16_tile(g["stream"], g["r_max"], out, out_dim, 0,
                                  code_bits=g.get("code_bits", 15))
        return out

    def unpack_f32_dev(self, g):
        out_dim, in_dim = g["shape"]
        out = torch.empty((out_dim, in_dim), dtype=torch.float32, device=self.device)
        self.unpack_into_f32(g["stream"], g["r_max"], out, code_bits=g.get("code_bits", 15))
        return out

    def warmup(self, shape=(64, 64)):
        out_dim, in_dim = shape
        n = out_dim * in_dim
        nv = (n + 2) // 3
        # 16-bit codes need 2*nv bytes + padding; compile both 15-bit and 16-bit specializations
        stream = torch.zeros(max(2 * nv + 256, 4096), dtype=torch.uint8, device=self.device)
        rmax = torch.ones((nv + 31) // 32 + 64, dtype=torch.float32, device=self.device)
        out = torch.empty((out_dim, in_dim), dtype=torch.float16, device=self.device)
        for cb in (15, 16):
            self.unpack_into_f16_tile(stream, rmax, out, out_dim, 0, code_bits=cb)
        torch.cuda.synchronize(self.device)
