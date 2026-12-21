"""ARC-SQ v5: 4D hyperspherical (H4) and D4-lattice codecs + analytical mixed precision.

V5 groups every **four** channel-aligned weights (column-major, same layout as v4)
into a 4D vector and encodes it with a pure 16/19/20-bit code stream:

  Hopf coordinates on S^3:  x = R cos(phi) cos(th1), y = R cos(phi) sin(th1)
                            z = R sin(phi) cos(th2), w = R sin(phi) sin(th2)
  phi is quantised with an equal-area transform (u = sin^2(phi) uniform in [0,1]).

Modes (bits/weight includes the fp16 block-radius scale per 32 4D vectors = 128 weights):
  h4_16 : 4+4+4+4 = 16 bits / 4 weights -> 4.125 bits/weight
  h4_19 : 5+5+4+5 = 19 bits / 4 weights -> 4.875 bits/weight  (3 high bits packed 8->3 bytes)
  h4_20 : 5+5+5+5 = 20 bits / 4 weights -> 5.125 bits/weight  (4 high bits packed 2->1 byte)
  d4_16 : D4 lattice (even-sum integer 4-tuples, 4 bits/coord, optimal block scale) -> 4.125 bits/weight

Analytical mixed precision (`analytical_mixed_precision`) uses only weight statistics
(no calibration data): excess kurtosis + output-channel anisotropy + a projection prior
(v_proj / o_proj / q_proj are treated as sensitive) to pick h4_19 for the most sensitive
layers and h4_16 for the rest, targeting ~4.5 bits/weight on average.

This module has no mandatory torch dependency at import time (NumPy codec only);
torch helpers import torch lazily.
"""
from __future__ import annotations

import numpy as np

V5_R_GROUPS = 32
V5_FORMAT = "arc_v5"
V5_VERSION = 2

# mode -> (theta1_bits, theta2_bits, phi_bits, radius_bits)
H4_MODES = {
    "h4_16": (4, 4, 4, 4),
    "h4_19": (5, 5, 4, 5),
    "h4_20": (5, 5, 5, 5),
}
D4_MODES = {"d4_16", "d4_20"}
ALL_MODES = set(H4_MODES) | D4_MODES


def code_bits_for(mode: str) -> int:
    if mode in H4_MODES:
        return sum(H4_MODES[mode])
    if mode == "d4_16":
        return 16
    if mode == "d4_20":
        return 20
    raise ValueError(f"unknown v5 mode: {mode}")


def mode_bits_per_weight(mode: str) -> float:
    """Nominal payload bits per compressed linear weight (code stream + fp16 block scale)."""
    return code_bits_for(mode) / 4.0 + 16.0 / (V5_R_GROUPS * 4)


def _pack_hi(vals: np.ndarray, hbits: int) -> np.ndarray:
    """Pack hbit values (0..2^hbits-1) little-endian into bytes."""
    v = np.asarray(vals, dtype=np.uint32).ravel()
    if v.size == 0:
        return np.zeros(0, dtype=np.uint8)
    if hbits == 4:
        pad = (-v.size) % 2
        if pad:
            v = np.pad(v, (0, pad))
        v = v.reshape(-1, 2)
        out = (v[:, 0] | (v[:, 1] << 4)).astype(np.uint8)
        return np.ascontiguousarray(out)
    if hbits == 3:
        pad = (-v.size) % 8
        if pad:
            v = np.pad(v, (0, pad))
        c = v.reshape(-1, 8)
        b0 = c[:, 0] | (c[:, 1] << 3) | ((c[:, 2] & 3) << 6)
        b1 = (c[:, 2] >> 2) | (c[:, 3] << 1) | (c[:, 4] << 4) | ((c[:, 5] & 1) << 7)
        b2 = (c[:, 5] >> 1) | (c[:, 6] << 2) | (c[:, 7] << 5)
        out = np.stack([b0, b1, b2], axis=1).astype(np.uint8)
        return np.ascontiguousarray(out).ravel()
    if hbits == 2:
        pad = (-v.size) % 4
        if pad:
            v = np.pad(v, (0, pad))
        c = v.reshape(-1, 4)
        out = c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)
        return np.ascontiguousarray(out.astype(np.uint8))
    raise ValueError(f"unsupported hi bits: {hbits}")


def _unpack_hi(buf: np.ndarray, hbits: int, count: int) -> np.ndarray:
    b = np.ascontiguousarray(buf, dtype=np.uint8).ravel()
    if count <= 0:
        return np.zeros(0, dtype=np.uint32)
    if hbits == 4:
        out = np.empty(b.size * 2, dtype=np.uint32)
        out[0::2] = b & 0xF
        out[1::2] = b >> 4
        return out[:count]
    if hbits == 3:
        g = b.size // 3
        c = b[: g * 3].reshape(g, 3).astype(np.uint32)
        b0, b1, b2 = c[:, 0], c[:, 1], c[:, 2]
        out = np.empty((g, 8), dtype=np.uint32)
        out[:, 0] = b0 & 7
        out[:, 1] = (b0 >> 3) & 7
        out[:, 2] = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
        out[:, 3] = (b1 >> 1) & 7
        out[:, 4] = (b1 >> 4) & 7
        out[:, 5] = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
        out[:, 6] = (b2 >> 2) & 7
        out[:, 7] = (b2 >> 5) & 7
        return out.ravel()[:count]
    if hbits == 2:
        out = np.empty(b.size * 4, dtype=np.uint32)
        out[0::4] = b & 3
        out[1::4] = (b >> 2) & 3
        out[2::4] = (b >> 4) & 3
        out[3::4] = (b >> 6) & 3
        return out[:count]
    raise ValueError(f"unsupported hi bits: {hbits}")


# =========================================================================
# H4 tables (fp16 angles -> cos/sin)
# =========================================================================

def _angle_tables(n: int):
    idx = np.arange(n, dtype=np.float32) + 0.5
    ang = idx / float(n) * (2.0 * np.pi) - np.pi
    return np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16)


def _phi_tables(n: int):
    u = (np.arange(n, dtype=np.float32) + 0.5) / float(n)
    phi = np.arcsin(np.sqrt(np.clip(u, 0.0, 1.0)))
    return np.cos(phi).astype(np.float16), np.sin(phi).astype(np.float16)


# cache for tables keyed by (bt1, bt2, bp)
_TABLE_CACHE = {}


def h4_tables(mode: str):
    bt1, bt2, bp, br = H4_MODES[mode]
    key = (bt1, bt2, bp)
    if key not in _TABLE_CACHE:
        t1c, t1s = _angle_tables(1 << bt1)
        t2c, t2s = _angle_tables(1 << bt2)
        pc, ps = _phi_tables(1 << bp)
        _TABLE_CACHE[key] = (t1c, t1s, t2c, t2s, pc, ps)
    return _TABLE_CACHE[key]


# =========================================================================
# H4 pack / unpack (NumPy)
# =========================================================================

def pack_h4_layer(W_np: np.ndarray, mode: str = "h4_19", r_groups: int = V5_R_GROUPS) -> dict:
    if mode not in H4_MODES:
        raise ValueError(f"not an H4 mode: {mode}")
    bt1, bt2, bp, br = H4_MODES[mode]
    n1, n2, npb, nr = 1 << bt1, 1 << bt2, 1 << bp, 1 << br
    W_np = np.asarray(W_np, dtype=np.float32)
    shape = W_np.shape
    flat = W_np.flatten(order="F")
    n = flat.size
    pad = (-n) % 4
    if pad:
        flat = np.pad(flat, (0, pad))
    v = flat.reshape(-1, 4)
    x0, x1, x2, x3 = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    R2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
    R = np.sqrt(R2)
    Rs = np.maximum(R, 1e-12)

    th1 = np.arctan2(x1, x0)
    th2 = np.arctan2(x3, x2)
    t1i = np.clip(np.floor((th1 + np.pi) / (2.0 * np.pi) * n1), 0, n1 - 1).astype(np.uint32)
    t2i = np.clip(np.floor((th2 + np.pi) / (2.0 * np.pi) * n2), 0, n2 - 1).astype(np.uint32)
    u = (x2 * x2 + x3 * x3) / np.maximum(R2, 1e-24)
    pi = np.clip(np.floor(u * npb), 0, npb - 1).astype(np.uint32)

    nv = R.size
    pg = (-nv) % r_groups
    Rp = np.pad(R, (0, pg)) if pg else R
    Rb = Rp.reshape(-1, r_groups)
    rmax_f16 = np.max(Rb, axis=1).astype(np.float16)
    rmax = np.maximum(rmax_f16.astype(np.float32), 1e-12)
    ri = np.clip(np.round(Rb / rmax[:, None] * float(nr - 1)), 0, nr - 1).astype(np.uint32)
    ri = ri.ravel()[:nv]

    code = (t1i | (t2i << bt1) | (pi << (bt1 + bt2)) | (ri << (bt1 + bt2 + bp))).astype(np.uint32)
    total_bits = bt1 + bt2 + bp + br
    low = (code & 0xFFFF).astype("<u2")
    stream = np.ascontiguousarray(low.view(np.uint8))
    hbits = total_bits - 16
    hi = np.zeros(0, dtype=np.uint8)
    if hbits > 0:
        hi = _pack_hi((code >> 16) & ((1 << hbits) - 1), hbits)
    return {
        "v5_mode": "h4",
        "mode": mode,
        "stream": stream,
        "hi": hi,
        "hbits": int(max(0, hbits)),
        "rmax": rmax_f16,
        "nv": int(nv),
        "n": int(n),
        "pad": int(pad),
        "shape": tuple(int(s) for s in shape),
        "code_bits": int(total_bits),
        "r_groups": int(r_groups),
        "bits_per_weight": float(total_bits / 4.0 + 16.0 / (r_groups * 4)),
    }


def unpack_h4_layer(p: dict) -> np.ndarray:
    """Reconstruct an H4 layer from a payload dict produced by pack_h4_layer / loader."""
    mode = p["mode"]
    bt1, bt2, bp, br = H4_MODES[mode]
    n1, n2, npb, nr = 1 << bt1, 1 << bt2, 1 << bp, 1 << br
    nv, n, pad, shape = int(p["nv"]), int(p["n"]), int(p.get("pad", 0)), tuple(p["shape"])
    r_groups = int(p.get("r_groups", V5_R_GROUPS))
    stream = np.ascontiguousarray(p["stream"], dtype=np.uint8).ravel()
    low = stream[: nv * 2].view("<u2").astype(np.uint32)
    total_bits = bt1 + bt2 + bp + br
    hbits = total_bits - 16
    if hbits > 0:
        hi = _unpack_hi(np.ascontiguousarray(p["hi"], dtype=np.uint8), hbits, nv)
        code = low | (hi << 16)
    else:
        code = low
    t1i = (code & (n1 - 1)).astype(np.int64)
    t2i = ((code >> bt1) & (n2 - 1)).astype(np.int64)
    pi = ((code >> (bt1 + bt2)) & (npb - 1)).astype(np.int64)
    ri = ((code >> (bt1 + bt2 + bp)) & (nr - 1)).astype(np.float32)
    t1c, t1s, t2c, t2s, pc, ps = [t.astype(np.float32) for t in h4_tables(mode)]
    Rq = ri / float(nr - 1) * np.repeat(
        np.asarray(p["rmax"], dtype=np.float32), r_groups
    )[:nv]
    c1, s1 = t1c[t1i], t1s[t1i]
    c2, s2 = t2c[t2i], t2s[t2i]
    cph, sph = pc[pi], ps[pi]
    a = Rq * cph
    b = Rq * sph
    out = np.empty((nv, 4), dtype=np.float32)
    out[:, 0] = a * c1
    out[:, 1] = a * s1
    out[:, 2] = b * c2
    out[:, 3] = b * s2
    flat = out.ravel()[:n]
    return flat.reshape(shape, order="F")


# =========================================================================
# D4 lattice codec (4D, even-sum integer tuples, per-block optimal scale)
# =========================================================================

def _d4_quantize_block(vb: np.ndarray, S: np.ndarray, qmin: int, qmax: int) -> np.ndarray:
    yf = vb / S[:, None, None]
    y = np.clip(np.rint(yf), qmin, qmax).astype(np.int32)
    for _ in range(2):
        odd = (y.sum(axis=2) & 1).astype(bool)
        if not odd.any():
            break
        err = yf - y
        idx = np.argmax(np.abs(err), axis=2)
        for bi, vi in zip(*np.where(odd)):
            j = int(idx[bi, vi])
            d = 1 if err[bi, vi, j] > 0 else -1
            ny = int(y[bi, vi, j]) + d
            if ny < qmin:
                ny = int(y[bi, vi, j]) - 1
            elif ny > qmax:
                ny = int(y[bi, vi, j]) + 1
            y[bi, vi, j] = ny
    return y


def pack_d4_layer(W_np: np.ndarray, qbits: int = 4, opt_scale: bool = True,
                  r_groups: int = V5_R_GROUPS) -> dict:
    """D4 lattice quantizer: coords in [-2^(b-1), 2^(b-1)-1] with even sum (nearest D4 point)."""
    W_np = np.asarray(W_np, dtype=np.float32)
    shape = W_np.shape
    flat = W_np.flatten(order="F")
    n = flat.size
    pad = (-n) % 4
    if pad:
        flat = np.pad(flat, (0, pad))
    v = flat.reshape(-1, 4)
    nv = v.shape[0]
    qmax = (1 << (qbits - 1)) - 1
    qmin = -(1 << (qbits - 1))
    pg = (-nv) % r_groups
    vb = np.pad(v, ((0, pg), (0, 0))) if pg else v
    vb = vb.reshape(-1, r_groups, 4)
    S = np.max(np.abs(vb), axis=(1, 2)).astype(np.float32) / float(qmax)
    S = np.maximum(S, 1e-12).astype(np.float16).astype(np.float32)
    y = _d4_quantize_block(vb, S, qmin, qmax)
    if opt_scale:
        for _ in range(3):
            num = np.sum(vb * y.astype(np.float32), axis=(1, 2))
            den = np.sum(y.astype(np.float32) ** 2, axis=(1, 2))
            S = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
            S = S.astype(np.float16).astype(np.float32)
            y = _d4_quantize_block(vb, S, qmin, qmax)
    y = y.reshape(-1, 4)[:nv]
    mask = (1 << qbits) - 1
    codes = (
        (y[:, 0].astype(np.uint32) & mask)
        | ((y[:, 1].astype(np.uint32) & mask) << qbits)
        | ((y[:, 2].astype(np.uint32) & mask) << (2 * qbits))
        | ((y[:, 3].astype(np.uint32) & mask) << (3 * qbits))
    ).astype(np.uint16)
    stream = np.ascontiguousarray(codes.astype("<u2").view(np.uint8))
    return {
        "v5_mode": "d4",
        "mode": "d4_16" if qbits == 4 else f"d4_{qbits * 4}",
        "stream": stream,
        "hi": np.zeros(0, dtype=np.uint8),
        "hbits": 0,
        "rmax": S.astype(np.float16),
        "nv": int(nv),
        "n": int(n),
        "pad": int(pad),
        "shape": tuple(int(s) for s in shape),
        "code_bits": int(qbits * 4),
        "r_groups": int(r_groups),
        "qbits": int(qbits),
        "bits_per_weight": float(qbits + 16.0 / (r_groups * 4)),
    }


def unpack_d4_layer(p: dict) -> np.ndarray:
    qbits = int(p.get("qbits", int(p.get("code_bits", 16)) // 4))
    mask = (1 << qbits) - 1
    sign = 1 << (qbits - 1)
    nv, n, shape = int(p["nv"]), int(p["n"]), tuple(p["shape"])
    r_groups = int(p.get("r_groups", V5_R_GROUPS))
    stream = np.ascontiguousarray(p["stream"], dtype=np.uint8).ravel()
    codes = stream[: nv * 2].view("<u2").astype(np.uint32)
    out = np.empty((nv, 4), dtype=np.float32)
    S = np.repeat(np.asarray(p["rmax"], dtype=np.float32), r_groups)[:nv]
    for c in range(4):
        v = ((codes >> (c * qbits)) & mask).astype(np.int32)
        v = np.where(v >= sign, v - (1 << qbits), v)
        out[:, c] = v.astype(np.float32) * S
    flat = out.ravel()[:n]
    return flat.reshape(shape, order="F")


def unpack_d4_torch(stream, rmax, out_dim, in_dim, r_groups=V5_R_GROUPS, qbits=4):
    """Unpack a D4 layer (column-major 4-tuples) to fp16 with PyTorch."""
    import torch
    n = int(out_dim) * int(in_dim)
    nv = (n + 3) // 4
    if stream.dtype == torch.uint8:
        raw = stream.contiguous().view(torch.uint8)[: nv * 2]
        codes = raw.view(torch.int16).to(torch.int32) & 0xFFFF
    else:
        codes = stream.contiguous().view(torch.int32)[:nv] & 0xFFFF
    mask = (1 << qbits) - 1
    sign = 1 << (qbits - 1)
    dev = codes.device
    rm = rmax.to(torch.float32).repeat_interleave(r_groups)[:nv]
    out = torch.empty((nv, 4), dtype=torch.float32, device=dev)
    for c in range(4):
        v = ((codes >> (c * qbits)) & mask).to(torch.int32)
        v = torch.where(v >= sign, v - (1 << qbits), v)
        out[:, c] = v.to(torch.float32) * rm
    flat = out.reshape(-1)[:n]
    # packing flattened W in Fortran order -> reshape (in_dim, out_dim) then transpose
    return flat.reshape(int(in_dim), int(out_dim)).t().contiguous().to(torch.float16)


def pack_layer_v5(W_np: np.ndarray, mode: str) -> dict:
    if mode in H4_MODES:
        return pack_h4_layer(W_np, mode)
    if mode == "d4_16":
        return pack_d4_layer(W_np, qbits=4)
    raise ValueError(f"unknown v5 mode: {mode}")


def unpack_layer_v5(p: dict) -> np.ndarray:
    mode = p.get("mode")
    if mode in H4_MODES:
        return unpack_h4_layer(p)
    if mode == "d4_16":
        return unpack_d4_layer(p)
    raise ValueError(f"unknown v5 mode: {mode}")


# =========================================================================
# Analytical mixed precision (no calibration data)
# =========================================================================

_SENSITIVE_PRIORS = (
    (".v_proj.weight", 1.0),
    (".o_proj.weight", 0.8),
    (".q_proj.weight", 0.5),
    (".k_proj.weight", 0.4),
    (".down_proj.weight", 0.3),
    ("lm_head.weight", 0.5),
    ("linear_attn.out_proj.weight", 0.4),
    ("linear_attn.in_proj_qkv.weight", 0.2),
    ("linear_attn.in_proj_z.weight", 0.1),
)


def weight_sensitivity(W_np: np.ndarray, name: str = "", max_samples: int = 2_000_000) -> dict:
    """Calibration-free layer sensitivity from weight statistics.

    Features: excess kurtosis (outliers), output-channel anisotropy (max/median row norm),
    and a small architecture prior favouring attention value/output projections.
    """
    w = np.asarray(W_np, dtype=np.float32).ravel()
    if w.size > max_samples:
        step = int(np.ceil(w.size / max_samples))
        w = w[::step]
    var = float(np.mean(w * w)) + 1e-20
    m4 = float(np.mean(w ** 4))
    kurt = max(0.0, m4 / (var * var) - 3.0)
    w2 = np.asarray(W_np, dtype=np.float32)
    if w2.ndim == 2:
        row = np.sqrt(np.sum(w2 * w2, axis=1, dtype=np.float64))
        med = float(np.median(row)) + 1e-20
        aniso = float(np.max(row) / med) if row.size else 1.0
    else:
        aniso = 1.0
    prior = 0.0
    for suffix, val in _SENSITIVE_PRIORS:
        if name.endswith(suffix):
            prior = val
            break
    return {"n": int(W_np.size), "kurtosis": kurt, "anisotropy": aniso, "prior": prior}


def score_layers(stats: dict) -> dict:
    """Normalise raw stats across layers into one comparable sensitivity score."""
    names = list(stats)
    if not names:
        return {}
    k = np.array([st["kurtosis"] for st in stats.values()], dtype=np.float64)
    a = np.array([st["anisotropy"] for st in stats.values()], dtype=np.float64)
    pr = np.array([st["prior"] for st in stats.values()], dtype=np.float64)

    def _z(x):
        return (x - x.mean()) / (x.std() + 1e-9)
    sc = 0.6 * _z(k) + 0.4 * _z(a) + pr
    return {n: float(s) for n, s in zip(names, sc)}


def analytical_mixed_precision(stats: dict, target_bits: float = 4.5,
                               low_mode: str = "h4_16", high_mode: str = "h4_19") -> dict:
    """Assign low/high precision per layer to meet a target average bits/weight.

    `stats` maps layer name -> {"n": weight_count, ...} (output of weight_sensitivity).
    Returns {name: mode}. Sensitive layers (highest score) get `high_mode`; the rest
    `low_mode`; greedy selection by weight share hits `target_bits` on average.
    """
    low_b = mode_bits_per_weight(low_mode)
    high_b = mode_bits_per_weight(high_mode)
    if target_bits <= low_b:
        return {n: low_mode for n in stats}
    if target_bits >= high_b or not stats:
        return {n: high_mode for n in stats}
    scores = score_layers(stats)
    total_n = sum(int(s["n"]) for s in stats.values())
    frac = (target_bits - low_b) / (high_b - low_b)
    budget = frac * total_n
    order = sorted(stats, key=lambda n: scores[n], reverse=True)
    modes = {n: low_mode for n in stats}
    used = 0
    for name in order:
        n = int(stats[name]["n"])
        if used + n <= budget + 0.5 * n and used < budget:
            modes[name] = high_mode
            used += n
        if used >= budget:
            break
    return modes


def weight_error_pct(rec: np.ndarray, orig: np.ndarray) -> float:
    r = np.asarray(rec, dtype=np.float64).ravel()
    o = np.asarray(orig, dtype=np.float64).ravel()
    return float(np.sqrt(np.sum((o - r) ** 2) / (np.sum(o * o) + 1e-30)) * 100.0)


# =========================================================================
# Torch helpers (lazy import): GPU fallback unpack + KV-cache quantisation
# =========================================================================

def _tables_torch(mode: str, device):
    import torch
    t1c, t1s, t2c, t2s, pc, ps = h4_tables(mode)
    def _t(a):
        return torch.from_numpy(a.astype(np.float32)).to(device)
    return tuple(_t(a) for a in (t1c, t1s, t2c, t2s, pc, ps))


def unpack_h4_torch(out, stream_low, stream_hi, rmax, mode, out_dim_full, o0=0):
    """Dequantise H4 rows [o0, o0+rows) of W(out_dim_full, in_dim) into out (rows, in_dim) fp16.

    Row-major output; codes are stored column-major (k = i*out_dim + o), same as v4.
    Slow fallback used when Triton is unavailable (CPU / unit tests).
    """
    import torch
    device = out.device
    rows, in_dim = out.shape
    bt1, bt2, bp, br = H4_MODES[mode]
    n1, n2, nr = 1 << bt1, 1 << bt2, 1 << br
    total_bits = bt1 + bt2 + bp + br
    hbits = total_bits - 16
    stream_low = stream_low.to(device)
    if stream_low.dtype == torch.uint8:
        stream_low = stream_low.view(torch.int16)
    low = stream_low.to(torch.int32) & 0xFFFF
    rmax = rmax.to(device).to(torch.float32)
    o = (torch.arange(rows, device=device) + int(o0)).to(torch.int64)
    i = torch.arange(in_dim, device=device).to(torch.int64)
    k = i[:, None] * int(out_dim_full) + o[None, :]          # (in_dim, rows)
    j = k // 4
    c = (k - 4 * j).to(torch.int64)
    code = low[j]
    if hbits > 0:
        hi_t = stream_hi.to(device).to(torch.uint8)
        if hbits == 3:
            bit = j * 3
            byte = (bit >> 3).to(torch.int64)
            sh = (bit & 7).to(torch.int32)
            b0 = hi_t[byte].to(torch.int32)
            b1 = hi_t[byte + 1].to(torch.int32)
            u = b0 | (b1 << 8)
            h = (u >> sh) & 7
        else:  # 4 bits
            byte = (j >> 1).to(torch.int64)
            sh = ((j & 1) * 4).to(torch.int32)
            h = (hi_t[byte].to(torch.int32) >> sh) & 0xF
        code = code | (h << 16)
    t1i = code & (n1 - 1)
    t2i = (code >> bt1) & (n2 - 1)
    pi = (code >> (bt1 + bt2)) & ((1 << bp) - 1)
    ri = ((code >> (bt1 + bt2 + bp)) & (nr - 1)).to(torch.float32)
    t1c, t1s, t2c, t2s, pc, ps = _tables_torch(mode, device)
    Rq = ri / float(nr - 1) * rmax[(j >> 5)]
    a = Rq * pc[pi]
    b = Rq * ps[pi]
    vals = torch.stack([a * t1c[t1i], a * t1s[t1i], b * t2c[t2i], b * t2s[t2i]], dim=-1)
    # vals: (in_dim, rows, 4) -> pick component c -> transpose to (rows, in_dim)
    w = vals.gather(-1, c.unsqueeze(-1)).squeeze(-1).t().contiguous()
    out.copy_(w.to(torch.float16))


def _pack_hi_torch(v_hi, hbits):
    import torch
    if hbits == 4:
        pad = (-v_hi.shape[-1]) % 2
        if pad:
            v_hi = torch.nn.functional.pad(v_hi, (0, pad))
        x = v_hi.reshape(*v_hi.shape[:-1], -1, 2)
        return (x[..., 0] | (x[..., 1] << 4)).to(torch.uint8)
    if hbits == 3:
        pad = (-v_hi.shape[-1]) % 8
        if pad:
            v_hi = torch.nn.functional.pad(v_hi, (0, pad))
        c = v_hi.reshape(*v_hi.shape[:-1], -1, 8).to(torch.int32)
        b0 = c[..., 0] | (c[..., 1] << 3) | ((c[..., 2] & 3) << 6)
        b1 = (c[..., 2] >> 2) | (c[..., 3] << 1) | (c[..., 4] << 4) | ((c[..., 5] & 1) << 7)
        b2 = (c[..., 5] >> 1) | (c[..., 6] << 2) | (c[..., 7] << 5)
        return torch.stack([b0, b1, b2], dim=-1).to(torch.uint8)
    raise ValueError(hbits)


def _unpack_hi_torch(buf, hbits, count):
    import torch
    if hbits == 4:
        x = buf.to(torch.int32)
        out = torch.stack([x & 0xF, (x >> 4) & 0xF], dim=-1).reshape(*buf.shape[:-1], -1)
        return out[..., :count]
    if hbits == 3:
        c = buf.to(torch.int32)
        b0, b1, b2 = c[..., 0], c[..., 1], c[..., 2]
        out = torch.stack([
            b0 & 7, (b0 >> 3) & 7, ((b0 >> 6) & 3) | ((b1 & 1) << 2),
            (b1 >> 1) & 7, (b1 >> 4) & 7, ((b1 >> 7) & 1) | ((b2 & 3) << 1),
            (b2 >> 2) & 7, (b2 >> 5) & 7,
        ], dim=-1).reshape(*buf.shape[:-2], -1)
        return out[..., :count]
    raise ValueError(hbits)


def quantize_kv_torch(x, mode: str = "h4_19"):
    """Quantise a tensor whose last dim is split into 4-tuples (e.g. KV cache head_dim).

    Returns a dict with compact uint16 low codes, packed hi bits, fp16 block scales
    and the original tail length. Uses 32-vector (128-value) blocks along the last dim.
    """
    import torch
    bt1, bt2, bp, br = H4_MODES[mode]
    n1, n2, npb, nr = 1 << bt1, 1 << bt2, 1 << bp, 1 << br
    D = x.shape[-1]
    pad = (-D) % 4
    xf = x.float()
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad))
    D4 = xf.shape[-1] // 4
    v = xf.reshape(*xf.shape[:-1], D4, 4)
    x0, x1, x2, x3 = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
    R2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
    R = torch.sqrt(R2)
    th1 = torch.atan2(x1, x0)
    th2 = torch.atan2(x3, x2)
    t1i = torch.clamp(torch.floor((th1 + np.pi) / (2 * np.pi) * n1), 0, n1 - 1).to(torch.int64)
    t2i = torch.clamp(torch.floor((th2 + np.pi) / (2 * np.pi) * n2), 0, n2 - 1).to(torch.int64)
    u = (x2 * x2 + x3 * x3) / R2.clamp_min(1e-24)
    pi = torch.clamp(torch.floor(u * npb), 0, npb - 1).to(torch.int64)
    # block scale: pad D4 to multiple of 32 and compute per-row groups
    gpad = (-D4) % V5_R_GROUPS
    Rg = torch.nn.functional.pad(R, (0, gpad)) if gpad else R
    Rb = Rg.reshape(*R.shape[:-1], -1, V5_R_GROUPS)
    rmax = Rb.amax(dim=-1).to(torch.float16)
    rmax32 = rmax.float().clamp_min(1e-12)
    ri = torch.round(R / rmax32.repeat_interleave(V5_R_GROUPS, dim=-1)[..., :D4] * (nr - 1)).clamp(0, nr - 1).to(torch.int64)
    code = t1i | (t2i << bt1) | (pi << (bt1 + bt2)) | (ri << (bt1 + bt2 + bp))
    low = (code & 0xFFFF).to(torch.uint16)
    total_bits = bt1 + bt2 + bp + br
    hbits = total_bits - 16
    hi = None
    if hbits > 0:
        hi = _pack_hi_torch((code >> 16) & ((1 << hbits) - 1), hbits)
    return {"low": low, "hi": hi, "rmax": rmax, "mode": mode, "D": int(D), "D4": int(D4), "tail_pad": int(pad)}


def dequantize_kv_torch(q: dict):
    import torch
    mode = q["mode"]
    bt1, bt2, bp, br = H4_MODES[mode]
    n1, n2, nr = 1 << bt1, 1 << bt2, 1 << br
    D4 = int(q["D4"])
    low = q["low"].to(torch.int64) & 0xFFFF
    total_bits = bt1 + bt2 + bp + br
    hbits = total_bits - 16
    if hbits > 0:
        hi = _unpack_hi_torch(q["hi"], hbits, D4).to(torch.int64)
        code = low | (hi << 16)
    else:
        code = low
    t1i = code & (n1 - 1)
    t2i = (code >> bt1) & (n2 - 1)
    pi = (code >> (bt1 + bt2)) & ((1 << bp) - 1)
    ri = ((code >> (bt1 + bt2 + bp)) & (nr - 1)).to(torch.float32)
    device = low.device
    t1c, t1s, t2c, t2s, pc, ps = _tables_torch(mode, device)
    rmax32 = q["rmax"].to(torch.float32).repeat_interleave(V5_R_GROUPS, dim=-1)[..., :D4]
    Rq = ri / float(nr - 1) * rmax32
    a = Rq * pc[pi]
    b = Rq * ps[pi]
    out = torch.stack([a * t1c[t1i], a * t1s[t1i], b * t2c[t2i], b * t2s[t2i]], dim=-1)
    out = out.reshape(*out.shape[:-2], D4 * 4)
    if q["tail_pad"]:
        out = out[..., : int(q["D"])]
    return out.to(torch.float16)


def kv_quant_memory_bytes(q: dict) -> int:
    n = q["low"].numel() * q["low"].element_size()
    if q["hi"] is not None:
        n += q["hi"].numel() * q["hi"].element_size()
    n += q["rmax"].numel() * q["rmax"].element_size()
    return int(n)
