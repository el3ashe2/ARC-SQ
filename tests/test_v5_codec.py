"""Unit tests for the ARC-SQ v5 4D codecs and analytical mixed-precision planner."""
import numpy as np

from arc_sq import v5


def _matrix(rows=64, cols=128, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, cols)).astype(np.float32)


def test_h4_roundtrip_modes():
    w = _matrix()
    prev_err = 1e9
    for mode in ("h4_16", "h4_19", "h4_20"):
        p = v5.pack_h4_layer(w, mode)
        rec = v5.unpack_h4_layer(p)
        assert rec.shape == w.shape
        err = v5.weight_error_pct(rec, w)
        assert err < 20.0, (mode, err)
        assert err <= prev_err + 0.5, (mode, err, prev_err)
        prev_err = err
        expected_bits = v5.H4_MODES[mode] and sum(v5.H4_MODES[mode])
        assert p["code_bits"] == expected_bits
        assert v5.mode_bits_per_weight(mode) == expected_bits / 4.0 + 0.125


def test_h4_bitstream_sizes():
    w = _matrix(128, 256)
    n = w.size
    for mode in ("h4_16", "h4_19", "h4_20"):
        p = v5.pack_h4_layer(w, mode)
        hbits = p["code_bits"] - 16
        assert p["stream"].size == n // 4 * 2
        if hbits == 3:
            assert p["hi"].size == (n // 4 + 7) // 8 * 3
        elif hbits == 4:
            assert p["hi"].size == (n // 4 + 1) // 2
        else:
            assert p["hi"].size == 0
        assert p["rmax"].dtype == np.float16
        assert p["rmax"].size == (n // 4 + 31) // 32


def test_d4_roundtrip_and_even_parity():
    w = _matrix(64, 128, seed=3)
    p = v5.pack_d4_layer(w, qbits=4)
    rec = v5.unpack_d4_layer(p)
    assert rec.shape == w.shape
    err = v5.weight_error_pct(rec, w)
    assert err < 20.0, err
    # every 4-tuple is a D4 point: even coordinate sum
    codes = p["stream"].view("<u2").reshape(-1)
    y = np.stack([(codes >> (4 * c)) & 0xF for c in range(4)], axis=1).astype(np.int32)
    y = np.where(y >= 8, y - 16, y)
    assert np.all(y.sum(axis=1) % 2 == 0)


def test_analytical_mixed_precision_budget():
    stats = {}
    for i in range(10):
        name = f"layer{i}.v_proj.weight" if i % 2 == 0 else f"layer{i}.up_proj.weight"
        stats[name] = v5.weight_sensitivity(
            np.random.default_rng(i).standard_normal((16, 64)).astype(np.float32), name
        )
    modes = v5.analytical_mixed_precision(stats, target_bits=4.5)
    assert set(modes.values()) <= {"h4_16", "h4_19"}
    avg = sum(v5.mode_bits_per_weight(m) * stats[n]["n"] for n, m in modes.items()) / sum(
        s["n"] for s in stats.values()
    )
    assert abs(avg - 4.5) < 0.15, avg
    # projection priors should push v_proj layers to high precision
    assert modes["layer0.v_proj.weight"] == "h4_19"


def test_kv_quantize_dequantize_torch():
    import torch
    from arc_sq import v5 as v5m
    x = torch.randn(2, 4, 17, 256, dtype=torch.float16)
    for mode in ("h4_16", "h4_19"):
        q = v5m.quantize_kv_torch(x, mode)
        rec = v5m.dequantize_kv_torch(q)
        assert rec.shape == x.shape
        err = float((rec.float() - x.float()).pow(2).sum().sqrt() / x.float().pow(2).sum().sqrt())
        assert err < 0.2, (mode, err)
        saved = v5m.kv_quant_memory_bytes(q)
        orig = x.numel() * x.element_size()
        assert saved < orig * 0.45, (mode, saved, orig)
