"""Read ``.arc`` container headers without importing torch.

An ``.arc`` file starts with the 8-byte magic ``ARCFMT01``, a little-endian
uint64 header length, and a UTF-8 JSON header.  The payload follows the header.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, Tuple, Union

MAGIC = b"ARCFMT01"


def _mib(n: int) -> float:
    return n / (1 << 20)


def read_arc_header(path: Union[str, Path]) -> Tuple[Dict[str, Any], int]:
    """Return ``(header_dict, payload_start_offset)`` for an ``.arc`` file."""
    path = Path(path).expanduser()
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"{path}: not an .arc file (bad magic {magic!r})")
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode("utf-8"))
        payload_start = f.tell()
    return header, payload_start


def inspect_arc(path: Union[str, Path]) -> Dict[str, Any]:
    """Read the header of an ``.arc`` file and summarise it without loading the model."""
    path = Path(path).expanduser()
    header, _ = read_arc_header(path)
    layers = header.get("layers", [])
    n_lin_w = sum(int(l.get("n", 0)) for l in layers)
    comp = int(header.get("compressed_bytes", 0))
    size = path.stat().st_size
    return {
        "path": str(path),
        "format": header.get("format"),
        "version": header.get("version"),
        "model_id": header.get("model_id"),
        "architectures": header.get("architectures"),
        "n_layers": len(layers),
        "n_linear_weights": n_lin_w,
        "compressed_bytes": comp,
        "compressed_mib": _mib(comp),
        "file_bytes": size,
        "file_mib": _mib(size),
        "bits_per_weight": (comp * 8.0 / n_lin_w) if n_lin_w else None,
        "has_lm_head": any(l.get("name") == "lm_head" for l in layers),
        "quant_embed": bool(header.get("quant_embed")),
        "codes16": all(int(l.get("code_bits", 15)) == 16 for l in layers) if layers else False,
        "has_tokenizer": bool(header.get("tokenizer_files")),
        "arc_params": header.get("arc_params"),
    }
