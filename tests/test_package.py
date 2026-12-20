"""Tests for the public ``arc_sq`` package surface (no GPU required)."""
from __future__ import annotations

import re

import pytest

import arc_sq

from conftest import requires_torch


def test_version_string():
    assert re.fullmatch(r"\d+\.\d+\.\d+", arc_sq.__version__)


def test_public_all():
    for name in ("__version__", "ARCModel", "ChatResult", "load", "convert", "inspect_arc", "inspect", "serve"):
        assert name in arc_sq.__all__
    for name in arc_sq.__all__:
        assert name in dir(arc_sq)


def test_unknown_attribute_raises():
    with pytest.raises(AttributeError):
        arc_sq.definitely_not_an_attribute  # noqa: B018


def test_header_exports_are_lazy_and_torch_free(fake_arc):
    info = arc_sq.inspect_arc(fake_arc)
    assert info["model_id"] == "tiny-test"
    assert arc_sq.inspect is arc_sq.inspect_arc
    # cached in module globals after first access
    assert arc_sq.__dict__["inspect_arc"] is arc_sq.inspect_arc


def test_lazy_mapping_points_to_real_attributes():
    from arc_sq import _LAZY

    for name, (mod, attr) in _LAZY.items():
        assert name in arc_sq.__all__
        assert mod and attr


@requires_torch
def test_api_exports_with_torch():
    assert callable(arc_sq.load)
    assert callable(arc_sq.convert)
    assert arc_sq.ARCModel.__name__ == "ARCModel"
    assert arc_sq.ChatResult.__name__ == "ChatResult"


@requires_torch
def test_submodules_importable():
    import arc_sq.api  # noqa: F401
    import arc_sq.codec  # noqa: F401
    import arc_sq.diffusion  # noqa: F401
    import arc_sq.entropy  # noqa: F401
    import arc_sq.eval  # noqa: F401
    import arc_sq.fast  # noqa: F401
    import arc_sq.format  # noqa: F401
    import arc_sq.generate  # noqa: F401
    import arc_sq.header  # noqa: F401
    import arc_sq.moe  # noqa: F401
    import arc_sq.torch_gpu  # noqa: F401
    import arc_sq.triton_gpu  # noqa: F401
