"""Backward-compatibility shim for :mod:`arc_sq.generate`.

Deprecated: import ``arc_sq.generate`` instead. Kept so existing scripts and
``python arc_fastgen.py ...`` invocations keep working.
"""
from __future__ import annotations

from arc_sq import generate as _impl

if __name__ == "__main__":
    _main = getattr(_impl, "main", None)
    if _main is None:
        raise SystemExit("arc_fastgen.py: this module has no command line; import arc_sq.generate instead")
    raise SystemExit(_main())

import sys as _sys

_sys.modules[__name__] = _impl
