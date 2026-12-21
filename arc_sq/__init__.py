"""ARC-SQ: calibration-free 3D spherical vector quantization for LLMs, MoE and diffusion models.

The package provides two entry points:

* **Python API** (lazy, so ``import arc_sq`` stays cheap)::

      import arc_sq

      # 1) convert a Hugging Face model into a single .arc file
      info = arc_sq.convert("Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B-arc.arc", r_bits=6)

      # 2) load and chat
      model = arc_sq.load("Qwen3.5-0.8B-arc.arc")
      print(model.chat("What is 17*23?"))

      for chunk in model.chat_stream("Explain why the sky is blue."):
          print(chunk["text"], end="", flush=True)

      # 3) inspect without loading, or serve an OpenAI-compatible API
      print(arc_sq.inspect("Qwen3.5-0.8B-arc.arc")["compressed_bytes"])
      arc_sq.serve("Qwen3.5-0.8B-arc.arc", port=8092)

* **Command line**: ``arc pack|chat|serve|pull`` and ``arc-server`` (see ``arc --help``).

Submodules: :mod:`arc_sq.format` (.arc container + pack/load), :mod:`arc_sq.api`
(``ARCModel``), :mod:`arc_sq.generate` (CUDA Graph decoder), :mod:`arc_sq.server`
(OpenAI-compatible HTTP server), :mod:`arc_sq.triton_gpu` / :mod:`arc_sq.torch_gpu`
(compute backends), :mod:`arc_sq.moe`, :mod:`arc_sq.diffusion`, :mod:`arc_sq.eval`,
:mod:`arc_sq.entropy`. V5 additions: :mod:`arc_sq.v5` (H4/D4 codecs, mixed precision, KV helpers), :mod:`arc_sq.v5_kernels` (Triton kernels), :mod:`arc_sq.v5_runtime` (fused V5 loader and ARC-KV cache), :mod:`arc_sq.cpu_kernels` (C++ CPU kernels).
"""
from __future__ import annotations

import importlib

__version__ = "5.0.0"

# public name -> (submodule, attribute)
_LAZY = {
    "ARCModel": ("api", "ARCModel"),
    "ChatResult": ("api", "ChatResult"),
    "load": ("api", "load"),
    "convert": ("api", "convert"),
    "inspect_arc": ("header", "inspect_arc"),
    "inspect": ("header", "inspect_arc"),
    "serve": ("server", "serve"),
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name: str):
    try:
        mod_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(f".{mod_name}", __name__), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
