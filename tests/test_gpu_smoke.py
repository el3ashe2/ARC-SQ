"""Optional end-to-end smoke test on a real ``.arc`` model.

Skipped unless ``ARC_TEST_MODEL`` points to a ``.arc`` file and a CUDA GPU is
available, e.g.::

    ARC_TEST_MODEL=/path/to/Qwen3.5-0.8B-arc.arc pytest -m slow tests/test_gpu_smoke.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from conftest import HAS_TORCH, requires_torch

MODEL = os.environ.get("ARC_TEST_MODEL")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.slow,
    pytest.mark.skipif(not MODEL, reason="set ARC_TEST_MODEL to a .arc file to run"),
    requires_torch,
]


def _require_cuda():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")


def test_inspect_real_model():
    import arc_sq

    path = Path(MODEL).expanduser()
    assert path.is_file()
    info = arc_sq.inspect(path)
    assert info["n_layers"] > 0
    assert info["compressed_bytes"] > 0
    assert 0 < info["bits_per_weight"] < 32


def test_load_and_chat():
    _require_cuda()
    import arc_sq

    with arc_sq.load(MODEL, use_graph=False, verbose=False) as model:
        assert model.model_id
        reply = model.chat("Reply with one word: hello", max_new_tokens=8)
        assert isinstance(reply.content, str) and reply.content.strip()
