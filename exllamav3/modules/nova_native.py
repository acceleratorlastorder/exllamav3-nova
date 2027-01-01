"""Bindings for the optional Nova CUDA helpers. Resolve once, outside the inference loop."""
from contextlib import ExitStack
import ctypes
from functools import cache
import os
from pathlib import Path
import sys
import warnings


_ROOT = Path(__file__).resolve().parents[1] / "_nova"
_SUFFIX = {"linux": ".so", "win32": ".dll"}.get(sys.platform)


@cache
def _library(name, release_gil):
    if _SUFFIX is None:
        return None
    path = _ROOT / (name + _SUFFIX)
    loader = ctypes.CDLL if release_gil else ctypes.PyDLL
    try:
        with ExitStack() as stack:
            # Windows ctypes does not search PATH for the toolkit's CUDA runtime.
            # Scope any extra search directories to this library load.
            if sys.platform == "win32":
                home = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")
                if home and Path(home).is_absolute():
                    for directory in (Path(home) / "bin", Path(home) / "bin/x64"):
                        if directory.is_dir():
                            stack.enter_context(os.add_dll_directory(str(directory)))
            return loader(str(path))
    except OSError as exc:
        warnings.warn(f"Nova could not load {path}. Using the fallback. {exc}", RuntimeWarning, stacklevel=2)
        return None


def bind(name, symbol, argtypes, *, release_gil=False, optional=False):
    """Return a typed entry point or None. Never retry a failed CUDA launch."""
    lib = _library(name, release_gil)
    if lib is None:
        return None
    fn = getattr(lib, symbol, None)
    if fn is None:
        if not optional:
            warnings.warn(f"Nova {name} lacks {symbol}. Rebuild the helpers to enable it.",
                          RuntimeWarning, stacklevel=2)
        return None
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int
    return fn
