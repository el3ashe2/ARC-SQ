"""ARC-SQ v5 runtime: V5Linear modules, v5 loader, ARC-KV quantized cache.

`load_arc_v5_fused` builds a Hugging Face model with all linear layers replaced by
:class:`V5Linear`, which decodes 4D H4 codes on the fly:

  * M == 1 (decode)  -> fused split-K Triton GEMV (`v5_kernels._v5_fused_gemv_kernel`)
  * M > 1  (prefill) -> fused Triton GEMM (`v5_kernels._v5_fused_gemm_kernel`)
  * no Triton / CPU   -> PyTorch chunked unpack fallback, or compiled C++/AVX2 GEMV

:class:`ArcKVCache` subclasses ``DynamicCache`` and stores the KV cache of
full-attention layers as quantised 4D H4 codes (ARC-KV), dequantising on read.
"""
from __future__ import annotations

import json
import os
import struct
import time
import mmap
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import v5
from .header import MAGIC
from .v5_kernels import H4TritonOps, triton_ok


class V5Ops:
    """Shared tables / Triton launcher for all V5Linear layers of a model."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.triton = triton_ok() and self.device.type == "cuda"
        self.ops = H4TritonOps(self.device) if self.triton else None
        self.cpu_lib = None
        self.scratch = None
        if self.device.type == "cpu":
            try:
                from .cpu_kernels import load_cpu_kernels
                self.cpu_lib = load_cpu_kernels()
            except Exception:
                self.cpu_lib = None

    def get_scratch(self, rows, in_dim):
        need = int(rows) * int(in_dim)
        if self.scratch is None or self.scratch.numel() < need:
            self.scratch = torch.empty(need, dtype=torch.float16, device=self.device)
        return self.scratch[:need].view(rows, in_dim)

    def tables(self, mode):
        return [torch.from_numpy(t.astype(np.float32)).to(self.device) for t in v5.h4_tables(mode)]

    def gemv_cpu(self, mode, x_fp16, stream_low, stream_hi, rmax, out_fp16):
        lib = self.cpu_lib
        if lib is None:
            return False
        n = int(out_fp16.shape[0])
        if n % 4 != 0:
            return False
        in_dim = int(x_fp16.shape[0])
        if int(mode.split("_")[1]) != 0:
            pass
        # cpu_kernels exposes h4_gemv(mode, stream_low, hi, rmax, x, out, out_dim, in_dim)
        return lib.h4_gemv(mode, stream_low, stream_hi, rmax, x_fp16, out_fp16, n, in_dim)


class V5Linear(torch.nn.Module):
    """Linear layer backed by ARC v5 compressed streams (4D H4 codes)."""

    def __init__(self, out_dim, in_dim, ops: V5Ops, mode="h4_19", bias=False):
        super().__init__()
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.in_features = self.in_dim
        self.out_features = self.out_dim
        self.ops = ops
        self.mode = mode
        self.code_bits = v5.code_bits_for(mode)
        self.stream = None      # low 16-bit stream view (uint8/int16)
        self.stream_hi = None   # packed high bits (uint8) or None
        self.r_max = None       # fp32 block radii (converted from fp16 on load)
        self.chunk = 8192
        self.prefill_mode = os.environ.get("ARC_V5_PREFILL", "scratch")  # scratch | triton | fused
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(out_dim, dtype=torch.float16))
        else:
            self.register_parameter("bias", None)

    def set_compressed(self, stream_low, stream_hi, rmax):
        self.stream = stream_low
        self.stream_hi = stream_hi
        self.r_max = rmax

    def unpack_rows(self, out, o0=0):
        """Unpack rows [o0, o0+rows) into out (rows, in_dim) fp16."""
        if self.ops.ops is not None:
            self.ops.ops.unpack_tile(self.mode, self.stream, self.stream_hi, self.r_max,
                                     out, self.out_dim, o0)
            return
        if self.mode not in v5.H4_MODES:
            w = v5.unpack_d4_torch(self.stream, self.r_max, self.out_dim, self.in_dim)
            out.copy_(w[o0:o0 + out.shape[0]])
            return
        # PyTorch fallback on CPU: full unpack then slice
        w = torch.empty((self.out_dim, self.in_dim), dtype=torch.float16, device=self.stream.device)
        v5.unpack_h4_torch(w, self.stream, self.stream_hi, self.r_max, self.mode, self.out_dim, 0)
        out.copy_(w[o0:o0 + out.shape[0]])

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_dim)
        M = x2.shape[0]
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        xin = x2 if x2.dtype == torch.float16 else x2.to(torch.float16)
        dev = x.device
        out = torch.empty((M, self.out_dim), dtype=torch.float16, device=dev)
        done = False
        if M == 1 and x.is_cuda and self.ops.ops is not None and self.out_dim % 4 == 0:
            xrow = xin[0].contiguous()
            self.ops.ops.gemv(self.mode, xrow, self.stream, self.stream_hi, self.r_max, out[0])
            done = True
        elif M == 1 and dev.type == "cpu" and self.ops.cpu_lib is not None and self.out_dim % 4 == 0:
            xrow = xin[0].contiguous()
            done = bool(self.ops.gemv_cpu(self.mode, xrow, self.stream, self.stream_hi,
                                          self.r_max, out[0]))
        elif (M > 1 and x.is_cuda and self.ops.ops is not None and self.out_dim % 4 == 0
              and self.prefill_mode == "fused"):
            # W5A16 fully-fused Triton GEMM (no fp16 weight scratch); slower than cuBLAS
            # on RTX 2070 because codes are decoded again per M tile, kept as an option.
            self.ops.ops.gemm(self.mode, xin, self.stream, self.stream_hi, self.r_max, out)
            done = True
        if not done and self.mode not in v5.H4_MODES:
            # D4 lattice mode: unpack the column-major layer once and call cuBLAS/torch.
            wfull = v5.unpack_d4_torch(self.stream, self.r_max, self.out_dim, self.in_dim)
            out.copy_(F.linear(xin, wfull))
            done = True
            del wfull
        if not done:
            # Prefill / batch path: dequantise into the shared fp16 scratch (chunked for
            # lm_head) and call cuBLAS F.linear, or the Triton W16A16 GEMM.
            chunk = self.chunk if (M <= 16 or self.out_dim > 65536) else max(self.chunk, 32768)
            chunk = min(self.out_dim, chunk)
            for o0 in range(0, self.out_dim, chunk):
                rows = min(chunk, self.out_dim - o0)
                wv = self.ops.get_scratch(rows, self.in_dim)
                self.unpack_rows(wv, o0)
                if self.prefill_mode == "triton" and x.is_cuda and self.ops.ops is not None:
                    from .v5_kernels import fp16_gemm
                    out[:, o0:o0 + rows] = fp16_gemm(xin, wv)
                else:
                    out[:, o0:o0 + rows] = F.linear(xin, wv)
        if self.bias is not None:
            out = out + self.bias
        if x.dtype != torch.float16:
            out = out.to(x.dtype)
        return out.reshape(orig_shape[:-1] + (self.out_dim,))


def gpu_backend():
    """Return the active compute backend name (cuda / rocm / cpu)."""
    if getattr(torch.version, "hip", None):
        return "rocm"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _read_exact(fh, offset, arr):
    fh.seek(offset)
    mv = memoryview(arr)
    total = mv.nbytes
    off = 0
    while off < total:
        n = fh.readinto(mv[off:])
        if not n:
            raise IOError("Unexpected end of .arc payload")
        off += n


def _copy_blob_to_gpu(fh, offset, size, device):
    buf = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    _read_exact(fh, offset, buf.numpy())
    out = buf.to(device, non_blocking=True)
    return out


def load_arc_v5_fused(fh, header, payload_start, path, device, with_tokenizer=True,
                      verbose=False, return_stats=False, cpu_modules=None):
    """Load an ARC v5 .arc file with fused V5 linear layers (called by format.load_arc_fused)."""
    from .format import (
        _model_classes, _instantiate_model, _load_quant_embed, _load_tokenizer,
        _read_exact as _fmt_read_exact, _payload_bias, _cpu_disable_fla_kernels,
    )
    device = torch.device(device) if isinstance(device, str) else device
    if device.type != "cuda":
        _cpu_disable_fla_kernels()
    t_start = time.perf_counter()
    stats = {}
    payload_bias = _payload_bias(payload_start, header)

    t0 = time.perf_counter()
    cfg, model_cls = _model_classes(header)
    with torch.device("meta"):
        model = _instantiate_model(model_cls, cfg, dtype=torch.float16)
    ops = V5Ops(device)
    arc_mods = {}
    for layer in header["layers"]:
        name = layer["name"]
        out_dim, in_dim = layer["shape"]
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        old = getattr(parent, child)
        new = V5Linear(out_dim, in_dim, ops, mode=layer["v5_mode"], bias=(old.bias is not None))
        setattr(parent, child, new)
        arc_mods[name] = new
    # temporarily replace Q8 embeddings before to_empty so no fp16 table is allocated
    for key in (header.get("quant_embed") or {}):
        mod_name = key.rsplit(".", 1)[0]
        pname, _, ch = mod_name.rpartition(".")
        parent = model.get_submodule(pname) if pname else model
        setattr(parent, ch, torch.nn.Identity())
    model.to_empty(device=device)
    _load_quant_embed(model, header, fh, payload_bias, device)
    if cpu_modules:
        all_mods = dict(model.named_modules())
        for mname in cpu_modules:
            all_mods[mname].to("cpu")
    gen_cfg = header.get("generation_config")
    if gen_cfg:
        try:
            from transformers import GenerationConfig
            model.generation_config = GenerationConfig.from_dict(gen_cfg)
        except Exception:
            pass
    model.eval()
    stats["model_create_s"] = time.perf_counter() - t0

    # stream payload to device (low streams, high streams, rmax) + nonlinear weights
    t0 = time.perf_counter()
    for layer in header["layers"]:
        m = arc_mods[layer["name"]]
        s_off, s_size = int(layer["stream_off"]), int(layer["stream_size"])
        low = _copy_blob_to_gpu(fh, payload_bias + s_off, s_size, device)
        if layer.get("hi_size", 0) > 0:
            hi = _copy_blob_to_gpu(fh, payload_bias + int(layer["hi_off"]), int(layer["hi_size"]), device)
        else:
            hi = None
        rmax_bytes = _copy_blob_to_gpu(fh, payload_bias + int(layer["rmax_off"]),
                                       int(layer["rmax_size"]), device)
        rmax = rmax_bytes.view(torch.float16).to(torch.float32)
        m.set_compressed(low, hi, rmax)
    nonlinear = header.get("nonlinear") or {}
    if nonlinear:
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        dtype_map = {"float16": torch.float16, "float32": torch.float32,
                     "bfloat16": torch.bfloat16, "int64": torch.int64, "int32": torch.int32,
                     "uint8": torch.uint8, "bool": torch.bool}
        for key, meta in nonlinear.items():
            size = int(meta["size"])
            buf = _copy_blob_to_gpu(fh, payload_bias + int(meta["off"]), size, device)
            dt = dtype_map[meta.get("dtype", "float16")]
            src = buf.view(dt).view(meta["shape"])
            dst = params.get(key)
            if dst is None:
                dst = buffers.get(key)
            if dst is None:
                raise KeyError(f"Tensor in .arc not found in model: {key}")
            with torch.no_grad():
                dst.copy_(src)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stats["stream_weights_s"] = time.perf_counter() - t0
    t_model_done = time.perf_counter()

    tok = None
    if with_tokenizer:
        t0 = time.perf_counter()
        tok = _load_tokenizer(header, fh, payload_bias, stats)
        if tok is not None:
            stats["tokenizer_total_s"] = time.perf_counter() - t0
    stats["model_only_s"] = t_model_done - t_start
    stats["total_s"] = time.perf_counter() - t_start
    stats["format"] = "arc_v5"
    stats["backend"] = gpu_backend()
    stats["v5_modes"] = {layer["name"]: layer["v5_mode"] for layer in header["layers"]}
    if verbose:
        print(f"Loaded (v5) {Path(path).name} in {stats['model_only_s']:.3f}s model-only "
              f"(avg {header.get('arc_params', {}).get('avg_bits_per_weight', 0):.3f} bits/w)", flush=True)
    if return_stats:
        return model, tok, stats
    return model, tok


# =========================================================================
# ARC-KV cache: analytical 4D H4 quantisation of full-attention KV cache
# =========================================================================

class ArcKVCache:
    """Factory/wrapper that builds a DynamicCache subclass with quantised full-attention KV.

    Usage::

        cache = make_arc_kv_cache(model, mode="h4_20")
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)

    The cache keeps ``linear_attention`` layer states in the parent DynamicCache
    (fp16) and stores ``full_attention`` layer K/V as quantised H4 codes.
    Default is ``h4_20`` (5.125 b/w, highest quality); ``h4_19`` saves more
    memory with a moderate quality drop, and ``h4_16`` is aggressive.
    """

    @staticmethod
    def build(model, mode="h4_20"):
        from transformers import DynamicCache
        cfg = model.config
        tc = cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg
        layer_types = list(getattr(tc, "layer_types", None) or [])
        full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
        if not full_layers:
            # fallback: treat every second layer as attention if layer_types missing
            full_layers = list(range(0, int(getattr(tc, "num_hidden_layers", 0)), 4))

        class _ArcKVCache(DynamicCache):
            def __init__(self):
                super().__init__(config=cfg)
                self.arc_mode = mode
                self.full_layers = set(full_layers)
                self._q = {}        # layer_idx -> {"k": qdict, "v": qdict}
                self.stats = {"quant_calls": 0, "full_layers": len(full_layers)}

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                if layer_idx not in self.full_layers:
                    return super().update(key_states, value_states, layer_idx, *args, **kwargs)
                qk = v5.quantize_kv_torch(key_states.contiguous(), self.arc_mode)
                qv = v5.quantize_kv_torch(value_states.contiguous(), self.arc_mode)
                prev = self._q.get(layer_idx)
                if prev is not None:
                    k_cat = torch.cat([v5.dequantize_kv_torch(prev["k"]), v5.dequantize_kv_torch(qk)], dim=-2)
                    v_cat = torch.cat([v5.dequantize_kv_torch(prev["v"]), v5.dequantize_kv_torch(qv)], dim=-2)
                    qk = v5.quantize_kv_torch(k_cat, self.arc_mode)
                    qv = v5.quantize_kv_torch(v_cat, self.arc_mode)
                self._q[layer_idx] = {"k": qk, "v": qv}
                self.stats["quant_calls"] += 1
                k_out = v5.dequantize_kv_torch(qk)
                v_out = v5.dequantize_kv_torch(qv)
                return k_out, v_out

            def get_seq_length(self, layer_idx=0):
                if layer_idx in self.full_layers and layer_idx in self._q:
                    return int(self._q[layer_idx]["k"]["low"].shape[-2])
                return super().get_seq_length(layer_idx)

            def memory_bytes(self):
                total = 0
                for pair in self._q.values():
                    total += v5.kv_quant_memory_bytes(pair["k"]) + v5.kv_quant_memory_bytes(pair["v"])
                return total

            def fp16_bytes(self):
                total = 0
                for pair in self._q.values():
                    q = pair["k"]
                    B, H, T, D = q["low"].shape[:-1] + (q["D"],)
                    total += 2 * B * H * T * D * 2
                return total

        return _ArcKVCache()


def make_arc_kv_cache(model, mode="h4_20"):
    """Return a DynamicCache subclass that H4-quantises full-attention KV states."""
    return ArcKVCache.build(model, mode=mode)
