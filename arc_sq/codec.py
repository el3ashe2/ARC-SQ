"""ARC v4 codec (pure NumPy): 3D spherical vector quantization pack/unpack.

This module has no torch dependency: it defines the codebook constants
(``DIR_TABLE``, 32 theta x 32 arc = 1024 unit directions), :func:`pack_arc_layer`
which quantises a weight matrix into 16-bit (ARC v4, default: 5+5+6 bits) or
15-bit (legacy ARC v3) codes, and re-exports the NumPy reference unpacker
(:func:`unpack_arc_numpy`, which handles both) from :mod:`arc_sq.fast`.
"""
from __future__ import annotations

import numpy as np

from .fast import build_dir_table, pack_codes15, unpack_arc_numpy

__all__ = [
    "N_THETA",
    "THETA_STEP",
    "THETA_CENTERS",
    "COS_EDGES",
    "COS_CENTERS",
    "ARC_R_GROUPS",
    "DIR_TABLE",
    "pack_arc_layer",
    "unpack_arc_numpy",
]


# =========================================================================
# معاملات arc_t5r5 (نفس ملفات الاختبار)
# =========================================================================

N_THETA = 32
THETA_STEP = (2.0 * np.pi) / N_THETA
THETA_CENTERS = -np.pi + (np.arange(N_THETA, dtype=np.float32) + 0.5) * THETA_STEP
COS_EDGES = np.linspace(1.0, -1.0, 33, dtype=np.float32)
COS_CENTERS = 0.5 * (COS_EDGES[:-1] + COS_EDGES[1:])
ARC_R_GROUPS = 32
DIR_TABLE = build_dir_table(COS_CENTERS, THETA_CENTERS)


def pack_arc_layer(W_np, codes16=False, r_bits=6):
    shape = W_np.shape
    flat = W_np.flatten(order="F")
    n = flat.size
    pad = (-n) % 3
    if pad:
        flat = np.pad(flat, (0, pad))
    vecs = flat.reshape(-1, 3)
    x, y, z = vecs[:, 0], vecs[:, 1], vecs[:, 2]
    R = np.sqrt(x * x + y * y + z * z)
    R_safe = np.maximum(R, 1e-12)

    cos_phi = z / R_safe
    arc_idx = np.clip(np.floor((1.0 - cos_phi) * 16.0), 0, 31).astype(np.uint32)

    theta = np.arctan2(y, x)
    theta_idx = np.clip(np.floor((theta + np.pi) / THETA_STEP), 0, 31).astype(np.uint32)

    nv = R.size
    pad_g = (-nv) % ARC_R_GROUPS
    R_pad = np.pad(R, (0, pad_g)) if pad_g else R
    Rb = R_pad.reshape(-1, ARC_R_GROUPS)
    r_max = np.max(Rb, axis=1).astype(np.float16)
    r_levels = (1 << int(r_bits)) - 1
    r_idx = np.clip(
        np.round(Rb / np.maximum(r_max[:, None].astype(np.float32), 1e-12) * float(r_levels)), 0, r_levels
    ).astype(np.uint32)
    r_idx = r_idx.ravel()[:nv]

    codes = arc_idx | (theta_idx << 5) | (r_idx << 10)
    use_u16 = bool(codes16) or int(r_bits) > 5
    if use_u16:
        # 16 بت/كود (uint16) — v4 uses all 16 bits (5+5+6); v3 codes16 pads 15-bit codes
        stream = np.ascontiguousarray(codes.astype("<u2")).view(np.uint8)
        code_bits = 16
    else:
        stream = pack_codes15(codes)
        code_bits = 15
    return {
        "stream": stream,
        "r_max": r_max,
        "nv": int(nv),
        "n": int(n),
        "pad": int(pad),
        "shape": tuple(int(v) for v in shape),
        "code_bits": code_bits,
        "r_bits": int(r_bits),
    }
