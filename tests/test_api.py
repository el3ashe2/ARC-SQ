"""Tests that need torch: CLI entry points, legacy shims and the server helper."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_server, requires_torch

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args], cwd=str(ROOT), capture_output=True, text=True, timeout=180
    )


@requires_torch
def test_cli_help_via_module():
    r = _run("-m", "arc_sq.format", "--help")
    assert r.returncode == 0, r.stderr
    for cmd in ("pack", "chat", "serve", "pull"):
        assert cmd in r.stdout


@requires_torch
def test_cli_help_via_legacy_shim_script():
    r = _run("arc_format.py", "--help")
    assert r.returncode == 0, r.stderr
    assert "pack" in r.stdout


@requires_torch
def test_api_cli_help_via_module():
    r = _run("-m", "arc_sq.api", "--help")
    assert r.returncode == 0, r.stderr
    assert "convert" in r.stdout and "run" in r.stdout


@requires_torch
def test_legacy_shims_alias_package_modules():
    import arc_format
    import arc_fast
    import arc_fastgen
    import arc_lib
    import arc_moe
    import arc_server
    import arc_torch_gpu
    import arc_triton_gpu

    from arc_sq import api, fast, format, generate, moe, server, torch_gpu, triton_gpu

    assert arc_format is format
    assert arc_lib is api
    assert arc_fast is fast
    assert arc_fastgen is generate
    assert arc_server is server
    assert arc_moe is moe
    assert arc_torch_gpu is torch_gpu
    assert arc_triton_gpu is triton_gpu
    # private helpers used by downstream scripts stay reachable through the shim
    assert hasattr(arc_format, "make_unpacker")
    assert hasattr(arc_format, "DIR_TABLE")


@requires_torch
def test_api_symbols_reexported():
    from arc_sq import api

    assert api.inspect_arc.__module__ == "arc_sq.header"
    import inspect

    sig = inspect.signature(api.load)
    assert list(sig.parameters)[:2] == ["path", "device"]


@requires_server
def test_serve_builds_cli_argv(monkeypatch):
    from arc_sq import server

    captured = {}

    def fake_main(argv=None):
        captured["argv"] = argv

    monkeypatch.setattr(server, "main", fake_main)
    server.serve(
        "model.arc",
        host="0.0.0.0",
        port=9001,
        embed_cpu=True,
        no_graph=False,
        idle_timeout=0,
        max_new_tokens=256,
    )
    argv = captured["argv"]
    assert argv[:6] == ["--arc", "model.arc", "--host", "0.0.0.0", "--port", "9001"]
    assert "--embed-cpu" in argv
    assert "--no-graph" not in argv
    assert argv[argv.index("--idle-timeout") + 1] == "0"
    assert argv[argv.index("--max-new-tokens") + 1] == "256"


@requires_server
def test_server_help_via_module():
    r = _run("-m", "arc_sq.server", "--help")
    assert r.returncode == 0, r.stderr
    assert "--arc" in r.stdout
