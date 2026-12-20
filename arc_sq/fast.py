import numpy as np

# =========================================================================
# حزم/فك 15 بت لكل متجه: 8 متجهات = 120 بت = 15 بايت بالضبط
# ترتيب البتات: LSB أولاً داخل كل مجموعة من 15 بايت (uint64 lo + uint64 hi)
# =========================================================================

_M15 = np.uint64(0x7FFF)


def pack_codes15(codes):
    """يحزم رموزاً 15-بت في 15 بايت لكل 8 رموز (بدون packbits)."""
    c = np.asarray(codes, dtype=np.uint32).ravel()
    n = c.size
    pad = (-n) % 8
    if pad:
        c = np.pad(c, (0, pad))
    c = c.reshape(-1, 8).astype(np.uint64)
    lo = (
        c[:, 0]
        | (c[:, 1] << 15)
        | (c[:, 2] << 30)
        | (c[:, 3] << 45)
        | ((c[:, 4] & np.uint64(0xF)) << 60)
    )
    hi = (
        (c[:, 4] >> 4)
        | (c[:, 5] << 11)
        | (c[:, 6] << 26)
        | (c[:, 7] << 41)
    )
    buf = np.zeros((c.shape[0], 16), dtype=np.uint8)
    u = buf.view("<u8")  # (G, 2): البايت 15 يبقى صفراً
    u[:, 0] = lo
    u[:, 1] = hi
    return np.ascontiguousarray(buf[:, :15]).ravel()


def unpack_codes15(stream):
    """يفك 15 بايت إلى 8 رموز 15-بت عبر إزاحات uint64 (بدون unpackbits)."""
    s = np.ascontiguousarray(stream, dtype=np.uint8).ravel()
    g = s.size // 15
    buf = np.zeros((g, 16), dtype=np.uint8)
    buf[:, :15] = s.reshape(g, 15)
    u = buf.view("<u8")
    lo = u[:, 0]
    hi = u[:, 1]
    out = np.empty((g, 8), dtype=np.uint16)
    out[:, 0] = lo & _M15
    out[:, 1] = (lo >> 15) & _M15
    out[:, 2] = (lo >> 30) & _M15
    out[:, 3] = (lo >> 45) & _M15
    out[:, 4] = ((lo >> 60) & np.uint64(0xF)) | ((hi & np.uint64(0x7FF)) << 4)
    out[:, 5] = (hi >> 11) & _M15
    out[:, 6] = (hi >> 26) & _M15
    out[:, 7] = (hi >> 41) & _M15
    return out.ravel()


def build_dir_table(cos_centers, theta_centers):
    """جدول 32×32 = 1024 متجه وحدة (12 كيلوبايت) بدل sin/cos/sqrt المتكررة.
    الفهرس = theta_idx * 32 + arc_idx = (code & 1023).
    """
    c_phi = np.asarray(cos_centers, dtype=np.float32)
    s_phi = np.sqrt(np.maximum(0.0, 1.0 - c_phi ** 2)).astype(np.float32)
    th = np.asarray(theta_centers, dtype=np.float32)
    tab = np.empty((32, 32, 3), dtype=np.float32)  # [theta, arc, 3]
    tab[:, :, 0] = np.cos(th)[:, None] * s_phi[None, :]
    tab[:, :, 1] = np.sin(th)[:, None] * s_phi[None, :]
    tab[:, :, 2] = c_phi[None, :]
    return np.ascontiguousarray(tab.reshape(1024, 3))


def _codes_from_stream_np(s, nv, code_bits):
    """استخراج أكواد nv من التيار: 16-بت (uint16 مباشرة) أو 15-بت (15 بايت لكل 8)."""
    if int(code_bits) == 16:
        return np.ascontiguousarray(s[: 2 * nv]).view("<u2")[:nv]
    g = s.size // 15
    buf = np.zeros((g, 16), dtype=np.uint8)
    buf[:, :15] = s.reshape(g, 15)
    u = buf.view("<u8")
    lo = u[:, 0]
    hi = u[:, 1]
    codes = np.empty((g, 8), dtype=np.uint16)
    codes[:, 0] = lo & 0x7FFF
    codes[:, 1] = (lo >> 15) & 0x7FFF
    codes[:, 2] = (lo >> 30) & 0x7FFF
    codes[:, 3] = (lo >> 45) & 0x7FFF
    codes[:, 4] = ((lo >> 60) & 0xF) | ((hi & 0x7FF) << 4)
    codes[:, 5] = (hi >> 11) & 0x7FFF
    codes[:, 6] = (hi >> 26) & 0x7FFF
    codes[:, 7] = (hi >> 41) & 0x7FFF
    return codes.ravel()[:nv]


def unpack_arc_numpy(p, dir_table, r_groups=32, r_bits=None):
    """فك arc بـ NumPy فقط: يدعم v4 (كود 16-بت 5+5+6) وv3 (15-بت محشو).

    r_bits=None يقرأها من p["r_bits"] (أو 5 افتراضياً لملفات v3 القديمة).
    """
    nv = p["nv"]
    n = p["n"]
    shape = p["shape"]
    if r_bits is None:
        r_bits = int(p.get("r_bits", 5))
    code_bits = int(p.get("code_bits", 15))
    s = np.ascontiguousarray(p["stream"], dtype=np.uint8).ravel()
    codes = _codes_from_stream_np(s, nv, code_bits)
    dir_idx = (codes & 1023).astype(np.intp)
    r_idx = (codes >> 10).astype(np.float32)
    rec = np.take(dir_table, dir_idx, axis=0)
    sc = np.repeat(p["r_max"].astype(np.float32), r_groups)[:nv]
    R = (r_idx / float((1 << int(r_bits)) - 1)) * sc
    recf = rec.ravel()
    np.multiply(recf, np.repeat(R, 3), out=recf)
    return recf[:n].reshape(shape, order="F")


def unpack_arc_torch(p, dir_table_torch, r_groups=32, r_bits=None):
    """فك arc نفسه لكن بالعمليات المتعددة الخيوط في PyTorch (يعيد مصفوفة C-contiguous).

    يدعم v4 (code_bits=16) وv3 (code_bits=15)؛ r_bits=None يقرأها من p["r_bits"].
    """
    import torch

    nv = p["nv"]
    n = p["n"]
    out_dim, in_dim = p["shape"]
    if r_bits is None:
        r_bits = int(p.get("r_bits", 5))
    code_bits = int(p.get("code_bits", 15))
    s = torch.from_numpy(np.ascontiguousarray(p["stream"], dtype=np.uint8))
    if code_bits == 16:
        codes = s[: 2 * nv].view(torch.int16).to(torch.int32) & 0xFFFF
    else:
        s = s[: (s.numel() // 15) * 15].view(-1, 15)
        g = s.shape[0]
        buf = torch.zeros((g, 16), dtype=torch.uint8)
        buf[:, :15] = s
        u = buf.view(torch.int64)
        lo = u[:, 0]
        hi = u[:, 1]
        m = 0x7FFF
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
    dir_idx = codes & 1023
    r_idx = (codes >> 10).to(torch.float32)
    rec = dir_table_torch.index_select(0, dir_idx)
    sc = torch.from_numpy(np.ascontiguousarray(p["r_max"], dtype=np.float32))
    sc = sc.repeat_interleave(r_groups)[:nv]
    R = (r_idx / float((1 << int(r_bits)) - 1)) * sc
    recf = rec.ravel()
    torch.mul(recf, R.repeat_interleave(3), out=recf)
    flat = recf[:n].reshape(in_dim, out_dim).t()
    return flat.contiguous().numpy()


try:
    import numba as _nb
except Exception:  # pragma: no cover
    _nb = None

if _nb is not None:
    @_nb.njit(parallel=True, cache=True)
    def _arc_unpack_kernel(stream, nv, n, r_max, dirs, out):
        # stream: بايتات 15-بت/متجه + 8 أصفار في النهاية للقراءة الآمنة
        for j in _nb.prange(nv):
            bit = j * 15
            byte = bit >> 3
            shift = bit & 7
            v = (
                np.uint32(stream[byte])
                | (np.uint32(stream[byte + 1]) << 8)
                | (np.uint32(stream[byte + 2]) << 16)
                | (np.uint32(stream[byte + 3]) << 24)
            )
            code = (v >> np.uint32(shift)) & np.uint32(0x7FFF)
            di = code & np.uint32(1023)
            sc = (np.float32(code >> np.uint32(10)) / np.float32(31.0)) * r_max[j >> 5]
            k = 3 * j
            if k < n:
                out[k] = dirs[di, 0] * sc
            if k + 1 < n:
                out[k + 1] = dirs[di, 1] * sc
            if k + 2 < n:
                out[k + 2] = dirs[di, 2] * sc


def unpack_arc_numba(p, dir_table, r_groups=32):
    """فك arc بـ numba: قراءة البتات من 15-بايت مباشرة + جدول الاتجاهات + خيوط متوازية.
    يعيد مصفوفة F-order (view بلا نسخ) كما في الدالة القديمة.
    """
    if _nb is None:
        raise RuntimeError("numba is not installed")
    stream = np.ascontiguousarray(p["stream"], dtype=np.uint8).ravel()
    sp = np.zeros(stream.size + 8, dtype=np.uint8)
    sp[: stream.size] = stream
    nv = p["nv"]
    n = p["n"]
    rmax = np.ascontiguousarray(p["r_max"], dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    _arc_unpack_kernel(sp, nv, n, rmax, dir_table, out)
    return out.reshape(p["shape"], order="F")


if _nb is not None:
    @_nb.njit(parallel=True, cache=True)
    def _arc_unpack_kernel_c(stream, n, r_max, dirs, out, out_dim, in_dim):
        # يكتب مباشرة بشكل C-contiguous (out_dim, in_dim) بلا خطوة transpose
        for o in _nb.prange(out_dim):
            row = o * in_dim
            for i in range(in_dim):
                k = o + i * out_dim
                j = k // 3
                c = k - 3 * j
                bit = j * 15
                byte = bit >> 3
                shift = bit & 7
                v = (
                    np.uint32(stream[byte])
                    | (np.uint32(stream[byte + 1]) << 8)
                    | (np.uint32(stream[byte + 2]) << 16)
                    | (np.uint32(stream[byte + 3]) << 24)
                )
                code = (v >> np.uint32(shift)) & np.uint32(0x7FFF)
                di = code & np.uint32(1023)
                sc = (np.float32(code >> np.uint32(10)) / np.float32(31.0)) * r_max[j >> 5]
                out[row + i] = dirs[di, c] * sc


def unpack_arc_numba_c(p, dir_table):
    """فك arc بـ numba ويكتب الناتج مباشرة C-contiguous (out, in) بلا نسخ transpose."""
    if _nb is None:
        raise RuntimeError("numba is not installed")
    stream = np.ascontiguousarray(p["stream"], dtype=np.uint8).ravel()
    sp = np.zeros(stream.size + 8, dtype=np.uint8)
    sp[: stream.size] = stream
    n = p["n"]
    out_dim, in_dim = p["shape"]
    rmax = np.ascontiguousarray(p["r_max"], dtype=np.float32)
    out = np.empty((out_dim, in_dim), dtype=np.float32)
    _arc_unpack_kernel_c(sp, n, rmax, dir_table, out.ravel(), out_dim, in_dim)
    return out


if _nb is not None:
    @_nb.njit(parallel=True, cache=True)
    def _arc_unpack_tile_kernel(stream, r_max, dirs, out, out_dim, in_dim, B):
        # بلاطات B×B: قراءة متسلسلة من stream وكتابة داخل البلاطة (تتسع للكاش)
        nt_i = (in_dim + B - 1) // B
        nt_o = (out_dim + B - 1) // B
        for t in _nb.prange(nt_o * nt_i):
            to = t // nt_i
            ti = t - to * nt_i
            o0 = to * B
            i0 = ti * B
            o1 = min(o0 + B, out_dim)
            i1 = min(i0 + B, in_dim)
            for i in range(i0, i1):
                base = i * out_dim
                for o in range(o0, o1):
                    k = base + o
                    j = k // 3
                    c = k - 3 * j
                    bit = j * 15
                    byte = bit >> 3
                    shift = bit & 7
                    v = (
                        np.uint32(stream[byte])
                        | (np.uint32(stream[byte + 1]) << 8)
                        | (np.uint32(stream[byte + 2]) << 16)
                        | (np.uint32(stream[byte + 3]) << 24)
                    )
                    code = (v >> np.uint32(shift)) & np.uint32(0x7FFF)
                    di = code & np.uint32(1023)
                    sc = (np.float32(code >> np.uint32(10)) / np.float32(31.0)) * r_max[j >> 5]
                    out[o * in_dim + i] = dirs[di, c] * sc


def unpack_arc_numba_tiled(p, dir_table, block=64):
    """فك arc بـ numba مع كتابة مباشرة C-contiguous عبر بلاطات (بلا transpose منفصل)."""
    if _nb is None:
        raise RuntimeError("numba is not installed")
    stream = np.ascontiguousarray(p["stream"], dtype=np.uint8).ravel()
    sp = np.zeros(stream.size + 8, dtype=np.uint8)
    sp[: stream.size] = stream
    out_dim, in_dim = p["shape"]
    rmax = np.ascontiguousarray(p["r_max"], dtype=np.float32)
    out = np.empty((out_dim, in_dim), dtype=np.float32)
    _arc_unpack_tile_kernel(sp, rmax, dir_table, out.ravel(), out_dim, in_dim, block)
    return out
