"""Shared pytest fixtures/helpers for the ARC-SQ test-suite (CPU-only by default)."""
from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAGIC = b"ARCFMT01"


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


HAS_TORCH = _has_module("torch")
HAS_FASTAPI = _has_module("fastapi") and _has_module("uvicorn")

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch is not installed")
requires_server = pytest.mark.skipif(not HAS_FASTAPI, reason="fastapi/uvicorn are not installed")


def build_arc_bytes(header: dict, payload: bytes = b"", magic: bytes = MAGIC) -> bytes:
    """Serialise a minimal ``.arc`` container (magic + header length + JSON header + payload)."""
    raw = json.dumps(header).encode("utf-8")
    return magic + struct.pack("<Q", len(raw)) + raw + payload


def sample_header() -> dict:
    return {
        "format": "arc",
        "version": 1,
        "model_id": "tiny-test",
        "architectures": ["Qwen2ForCausalLM"],
        "compressed_bytes": 1_000_000,
        "quant_embed": True,
        "tokenizer_files": ["tokenizer.json"],
        "arc_params": {"r_bits": 6},
        "layers": [
            {"name": "model.layers.0.self_attn.q_proj", "n": 4096, "code_bits": 16},
            {"name": "lm_head", "n": 4096, "code_bits": 16},
        ],
    }


@pytest.fixture
def fake_arc(tmp_path: Path) -> Path:
    """A tiny valid ``.arc`` file (header only, empty payload) for header tests."""
    p = tmp_path / "tiny.arc"
    p.write_bytes(build_arc_bytes(sample_header(), payload=b"\x00" * 16))
    return p
