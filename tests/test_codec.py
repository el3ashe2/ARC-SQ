"""Tests for the pure-NumPy ARC codec (pack/unpack round-trips)."""
from __future__ import annotations

import numpy as np
import pytest

from arc_sq.codec import DIR_TABLE, ARC_R_GROUPS, pack_arc_layer, unpack_arc_numpy
from arc_sq.fast import build_dir_table, pack_codes15, unpack_codes15


@pytest.mark.parametrize("n", [8, 16, 24, 32, 40, 100])
def test_pack_codes15_roundtrip(n):
    rng = np.random.default_rng(1234 + n)
    codes = rng.integers(0, 1 << 15, size=n, dtype=np.uint32)
    stream = pack_codes15(codes)
    assert stream.nbytes == ((n + 7) // 8) * 15
    back = unpack_codes15(stream)
    assert np.array_equal(back[:n].astype(np.uint32), codes)


def test_pack_codes15_extreme_values():
    codes = np.array([0, 1, 0x7FFF, 0x4000, 0x2000, 0x1000, 0x0800, 0x7FFE], dtype=np.uint32)
    stream = pack_codes15(codes)
    assert stream.nbytes == 15
    assert np.array_equal(unpack_codes15(stream).astype(np.uint32), codes)


def test_dir_table_shape_and_norm():
    assert DIR_TABLE.shape == (1024, 3)
    norms = np.linalg.norm(DIR_TABLE, axis=1)
    assert np.all(norms > 0.999)
    assert np.all(norms < 1.001)


def _decode_u16_stream(p, r_bits):
    """Reference 16-bit decode using only numpy (mirrors the GPU unpacker)."""
    codes = np.frombuffer(p["stream"].tobytes(), dtype="<u2")[: p["nv"]].astype(np.uint32)
    dir_idx = (codes & 1023).astype(np.intp)
    r_idx = (codes >> 10).astype(np.float32)
    rec = DIR_TABLE[dir_idx]
    sc = np.repeat(p["r_max"].astype(np.float32), ARC_R_GROUPS)[: p["nv"]]
    R = (r_idx / float((1 << r_bits) - 1)) * sc
    out = (rec * R[:, None]).ravel()[: p["n"]]
    return out.reshape(p["shape"], order="F")


@pytest.mark.parametrize("shape", [(64, 96), (5, 7), (1, 3), (33, 17)])
def test_v3_15bit_roundtrip(shape):
    rng = np.random.default_rng(7)
    W = rng.standard_normal(shape).astype(np.float32)
    p = pack_arc_layer(W, codes16=False, r_bits=5)
    assert p["code_bits"] == 15
    assert p["shape"] == shape
    assert p["nv"] == -(-W.size // 3)
    rec = unpack_arc_numpy(p, DIR_TABLE, r_groups=ARC_R_GROUPS, r_bits=5)
    assert rec.shape == shape
    rel = np.linalg.norm(rec - W) / np.linalg.norm(W)
    assert rel < 0.10, f"relative reconstruction error too high: {rel:.4f}"


@pytest.mark.parametrize("r_bits,limit", [(6, 0.08), (5, 0.10)])
def test_v4_16bit_roundtrip(r_bits, limit):
    rng = np.random.default_rng(11)
    W = rng.standard_normal((48, 64)).astype(np.float32)
    p = pack_arc_layer(W, codes16=True, r_bits=r_bits)
    assert p["code_bits"] == 16
    assert p["stream"].nbytes == p["nv"] * 2
    rec = _decode_u16_stream(p, r_bits)
    assert rec.shape == W.shape
    rel = np.linalg.norm(rec - W) / np.linalg.norm(W)
    assert rel < limit, f"relative reconstruction error too high: {rel:.4f}"


def test_zero_layer_has_no_nan():
    W = np.zeros((8, 8), dtype=np.float32)
    p = pack_arc_layer(W, codes16=True, r_bits=6)
    rec = _decode_u16_stream(p, 6)
    assert np.all(np.isfinite(rec))
    assert np.allclose(rec, 0.0)


def test_r_bits_gt_5_forces_16bit():
    W = np.ones((8, 8), dtype=np.float32)
    p = pack_arc_layer(W, codes16=False, r_bits=6)
    assert p["code_bits"] == 16
    assert p["stream"].nbytes == p["nv"] * 2


def test_build_dir_table_matches_codec_table():
    from arc_sq.codec import COS_CENTERS, THETA_CENTERS

    assert np.array_equal(build_dir_table(COS_CENTERS, THETA_CENTERS), DIR_TABLE)


def test_default_pack_is_v4_16bit():
    """pack_arc_layer() defaults to ARC v4: full 16-bit code (5+5+6), uint16 stream."""
    rng = np.random.default_rng(3)
    W = rng.standard_normal((40, 48)).astype(np.float32)
    p = pack_arc_layer(W)
    assert p["code_bits"] == 16
    assert p["r_bits"] == 6
    assert p["stream"].nbytes == p["nv"] * 2
    # unpack_arc_numpy reads r_bits/code_bits from the packed dict when not passed
    rec = unpack_arc_numpy(p, DIR_TABLE)
    assert rec.shape == W.shape
    rel = np.linalg.norm(rec - W) / np.linalg.norm(W)
    assert rel < 0.08, f"relative reconstruction error too high: {rel:.4f}"


def test_unpack_arc_numpy_v4_matches_reference_decoder():
    rng = np.random.default_rng(5)
    W = rng.standard_normal((24, 32)).astype(np.float32)
    p = pack_arc_layer(W, codes16=True, r_bits=6)
    a = unpack_arc_numpy(p, DIR_TABLE, r_bits=6)
    b = _decode_u16_stream(p, 6)
    assert np.array_equal(a, b)


def test_v3_15bit_still_supported():
    rng = np.random.default_rng(9)
    W = rng.standard_normal((24, 32)).astype(np.float32)
    p = pack_arc_layer(W, codes16=False, r_bits=5)
    assert p["code_bits"] == 15 and p["r_bits"] == 5
    assert p["stream"].nbytes == ((p["nv"] + 7) // 8) * 15
    rec = unpack_arc_numpy(p, DIR_TABLE, r_bits=5)
    rel = np.linalg.norm(rec - W) / np.linalg.norm(W)
    assert rel < 0.10
