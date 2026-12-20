"""Tests for the ``.arc`` header reader (pure Python, no torch)."""
from __future__ import annotations

import json
import struct

import pytest

from arc_sq import inspect_arc, inspect
from arc_sq.header import MAGIC, read_arc_header

from conftest import build_arc_bytes, sample_header


def test_read_header_offset_and_contents(fake_arc):
    header, payload_start = read_arc_header(fake_arc)
    assert header["model_id"] == "tiny-test"
    assert payload_start == 8 + 8 + len(json.dumps(sample_header()).encode("utf-8"))
    assert fake_arc.stat().st_size - payload_start == 16


def test_inspect_arc_summary(fake_arc):
    info = inspect_arc(fake_arc)
    assert info["n_layers"] == 2
    assert info["n_linear_weights"] == 8192
    assert info["compressed_bytes"] == 1_000_000
    assert info["bits_per_weight"] == pytest.approx(1_000_000 * 8 / 8192)
    assert info["has_lm_head"] is True
    assert info["quant_embed"] is True
    assert info["codes16"] is True
    assert info["has_tokenizer"] is True
    assert info["arc_params"] == {"r_bits": 6}
    assert info["file_bytes"] == fake_arc.stat().st_size


def test_inspect_alias_is_inspect_arc(fake_arc):
    assert inspect is inspect_arc
    assert inspect(fake_arc) == inspect_arc(fake_arc)


def test_read_header_accepts_str_path(fake_arc):
    header, _ = read_arc_header(str(fake_arc))
    assert header["model_id"] == "tiny-test"


def test_bad_magic_is_rejected(tmp_path):
    bad = tmp_path / "bad.arc"
    bad.write_bytes(build_arc_bytes(sample_header(), magic=b"NOTARC00"))
    with pytest.raises(ValueError, match="not an .arc file"):
        read_arc_header(bad)


def test_codes16_false_when_mixed_bits(tmp_path):
    header = sample_header()
    header["layers"][0]["code_bits"] = 15
    p = tmp_path / "mixed.arc"
    p.write_bytes(build_arc_bytes(header))
    info = inspect_arc(p)
    assert info["codes16"] is False


def test_magic_constant():
    assert MAGIC == b"ARCFMT01"
    assert struct.unpack("<Q", struct.pack("<Q", 123))[0] == 123
