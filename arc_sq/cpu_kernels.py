"""ctypes loader for the optional C++ CPU kernels (csrc/arc_cpu.cpp).

Build with ``scripts/build_cpu_kernels.sh``; it creates ``csrc/build/arc_cpu_scalar.so``
(plus ``_avx2`` / ``_avx512`` variants). At runtime the best variant supported by
the CPU is selected (``/proc/cpuinfo`` flags on Linux).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from . import v5

_ROOT = Path(__file__).resolve().parents[1]
_BUILD = _ROOT / "csrc" / "build"


def _cpu_flags() -> set:
    try:
        txt = Path("/proc/cpuinfo").read_text()
        for line in txt.splitlines():
            if line.lower().startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except Exception:
        pass
    return set()


class CpuKernels:
    def __init__(self, lib, name: str, isa: int):
        self.lib = lib
        self.name = name
        self.isa = isa
        self.lib.arc_h4_gemv.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_void_p, ctypes.c_void_p,
                                                               ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.arc_h4_gemv.restype = None
        self._tabs = {}

    def _tables(self, mode):
        t = self._tabs.get(mode)
        if t is None:
            t = tuple(np.ascontiguousarray(a, dtype=np.float32) for a in v5.h4_tables(mode))
            self._tabs[mode] = t
        return t

    def h4_gemv(self, mode, stream_low, hi, rmax, x, out, out_dim, in_dim):
        """Compute out[out_dim] (fp16) = W @ x (fp16) using the compiled C++ kernel."""
        if mode not in v5.H4_MODES:
            return False
        if stream_low.device.type != "cpu":
            return False
        s = stream_low.detach().contiguous()
        if s.dtype == __import__("torch").uint8:
            s = s.view(__import__("torch").int16)
        s_np = np.ascontiguousarray(s.view(__import__("torch").int16).numpy().view(np.uint16))
        hi_np = None
        if hi is not None and hi.numel() > 0:
            hi_np = np.ascontiguousarray(hi.detach().to("cpu").numpy().view(np.uint8))
        else:
            hi_np = np.zeros(16, dtype=np.uint8)
        rmax_np = np.ascontiguousarray(rmax.detach().to("cpu").numpy(), dtype=np.float32)
        x_np = np.ascontiguousarray(x.detach().to("cpu").float().numpy(), dtype=np.float32)
        out_np = np.zeros(int(out_dim), dtype=np.float32)
        tabs = self._tables(mode)
        cb = v5.code_bits_for(mode)
        self.lib.arc_h4_gemv(
            s_np.ctypes.data, hi_np.ctypes.data, rmax_np.ctypes.data,
            tabs[0].ctypes.data, tabs[1].ctypes.data, tabs[2].ctypes.data,
            tabs[3].ctypes.data, tabs[4].ctypes.data, tabs[5].ctypes.data,
            x_np.ctypes.data, out_np.ctypes.data,
            int(out_dim), int(in_dim), int(cb),
        )
        out.copy_(__import__("torch").from_numpy(out_np).to(out.dtype))
        return True


def load_cpu_kernels():
    """Return CpuKernels for the best available build, or None if none was built."""
    flags = _cpu_flags()
    if "avx512f" in flags and (_BUILD / "arc_cpu_avx512.so").exists():
        order = ["avx512", "avx2", "scalar"]
    elif "avx2" in flags and "fma" in flags and (_BUILD / "arc_cpu_avx2.so").exists():
        order = ["avx2", "scalar"]
    else:
        order = ["scalar"]
    for name in order:
        p = _BUILD / f"arc_cpu_{name}.so"
        if p.exists():
            try:
                lib = ctypes.CDLL(str(p))
                lib.arc_cpu_isa.restype = ctypes.c_int
                return CpuKernels(lib, name, int(lib.arc_cpu_isa()))
            except Exception:
                continue
    return None
