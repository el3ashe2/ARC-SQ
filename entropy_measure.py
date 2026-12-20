"""Backward-compatibility shim for :mod:`arc_sq.entropy`.

Deprecated: import ``arc_sq.entropy`` instead. Kept so existing scripts and
``python entropy_measure.py ...`` invocations keep working.
"""
from __future__ import annotations

from arc_sq import entropy as _impl

if __name__ == "__main__":
    _main = getattr(_impl, "main", None)
    if _main is None:
        raise SystemExit("entropy_measure.py: this module has no command line; import arc_sq.entropy instead")
    raise SystemExit(_main())

import sys as _sys

_sys.modules[__name__] = _impl
