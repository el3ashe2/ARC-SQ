"""Backward-compatibility shim for :mod:`arc_sq.diffusion`.

Deprecated: import ``arc_sq.diffusion`` instead. Kept so existing scripts and
``python arc_diffusion.py ...`` invocations keep working.
"""
from __future__ import annotations

from arc_sq import diffusion as _impl

if __name__ == "__main__":
    _main = getattr(_impl, "main", None)
    if _main is None:
        raise SystemExit("arc_diffusion.py: this module has no command line; import arc_sq.diffusion instead")
    raise SystemExit(_main())

import sys as _sys

_sys.modules[__name__] = _impl
