"""
File tracking for I/O done in native code (AUDIT-7, fix plan 4.2).

The virtual filesystem interposes on Python-level file functions (``open``,
``os.stat``, ...). Libraries that open files in C or C++ bypass those, so a
cell that writes ``data.parquet`` with pyarrow recorded no ``File`` write, and
a later reader was not invalidated. This module wraps the Python entry points
of such libraries and records the path argument as a read or a write.

Wrappers are installed lazily: at the start of each cell, for every target
module already imported (``sys.modules``), so FlowBook never imports pyarrow,
h5py or pytables itself. A wrapper records nothing unless the path is a
``str``/``PathLike`` (file objects already went through ``open``).

In full VFS mode, a write under the notebook directory is redirected to the
overlay and a read resolves overlay-first, as for ``open``.
"""

import functools
import os
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

# (module, attribute, kind, path argument position, path keyword names)
# kind: "read", "write", or "h5" (mode decides; see _h5_kind)
_TARGETS: List[Tuple[str, str, str, int, Tuple[str, ...]]] = [
    ("pyarrow.parquet", "read_table", "read", 0, ("source",)),
    ("pyarrow.parquet", "read_metadata", "read", 0, ("where",)),
    ("pyarrow.parquet", "read_schema", "read", 0, ("where",)),
    ("pyarrow.parquet", "ParquetFile", "read", 0, ("source",)),
    ("pyarrow.parquet", "write_table", "write", 1, ("where",)),
    ("pyarrow.parquet", "ParquetWriter", "write", 0, ("where",)),
    ("pyarrow.feather", "read_table", "read", 0, ("source",)),
    ("pyarrow.feather", "read_feather", "read", 0, ("source",)),
    ("pyarrow.feather", "write_feather", "write", 1, ("dest",)),
    ("pyarrow.csv", "read_csv", "read", 0, ("input_file",)),
    ("pyarrow.csv", "open_csv", "read", 0, ("input_file",)),
    ("pyarrow.csv", "write_csv", "write", 1, ("output_file",)),
    ("pyarrow.orc", "read_table", "read", 0, ("source",)),
    ("pyarrow.orc", "write_table", "write", 1, ("where",)),
    ("pyarrow.json", "read_json", "read", 0, ("input_file",)),
    ("pandas", "read_parquet", "read", 0, ("path",)),
    ("pandas", "read_feather", "read", 0, ("path",)),
    ("pandas", "read_orc", "read", 0, ("path",)),
    ("pandas", "read_hdf", "read", 0, ("path_or_buf",)),
    ("pandas.core.frame", "DataFrame.to_parquet", "write", 1, ("path",)),
    ("pandas.core.frame", "DataFrame.to_feather", "write", 1, ("path",)),
    ("pandas.core.frame", "DataFrame.to_orc", "write", 1, ("path",)),
    ("pandas.core.generic", "NDFrame.to_hdf", "h5pandas", 1, ("path_or_buf",)),
    ("h5py", "File", "h5", 0, ("name",)),
    ("tables", "open_file", "h5", 0, ("filename",)),
]

# The VirtualFileSystem the wrappers report to, and what was wrapped
_state: Dict[str, Any] = {"vfs": None, "installed": {}}


def _path_of(value) -> Optional[str]:
    if isinstance(value, (str, os.PathLike)):
        try:
            p = os.fspath(value)
        except TypeError:
            return None
        if isinstance(p, bytes):
            p = os.fsdecode(p)
        if "://" in p:          # s3://, gs://, http:// — not a local file
            return None
        return p
    return None


def _h5_kind(args, kwargs, pos) -> str:
    mode = kwargs.get("mode")
    if mode is None and len(args) > pos + 1 and isinstance(args[pos + 1], str):
        mode = args[pos + 1]
    mode = mode or "r"
    if mode == "r":
        return "read"
    if mode in ("w", "w-", "x"):
        return "write"
    return "readwrite"          # "r+", "a"


def _h5pandas_kind(args, kwargs, pos) -> str:
    mode = kwargs.get("mode", "a")
    return "write" if mode == "w" else "readwrite"


def _redirect(vfs, path: str, kind: str) -> str:
    """Full VFS mode: the path the native call should use."""
    if not getattr(vfs, "enabled", False):
        return path
    abs_path = os.path.abspath(path)
    if not vfs._should_overlay(abs_path):
        return path
    if kind == "read":
        return vfs._resolve_read_path(abs_path)
    overlay = vfs._to_overlay_path(abs_path)
    with vfs.suspended():
        os.makedirs(os.path.dirname(overlay), exist_ok=True)
        if kind == "readwrite" and not os.path.exists(overlay):
            src = vfs._resolve_read_path(abs_path)
            if src != overlay and os.path.isfile(src):
                shutil.copy2(src, overlay)
    return overlay


def _wrap(original: Callable, kind: str, pos: int, names: Tuple[str, ...],
          is_method: bool) -> Callable:
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        vfs = _state["vfs"]
        if vfs is None or not (vfs.enabled or vfs.tracking_only) or vfs._suspended:
            return original(*args, **kwargs)
        # For a method, pos counts self as argument 0
        key = None
        path = None
        if len(args) > pos:
            path = _path_of(args[pos])
            key = pos
        else:
            for n in names:
                if n in kwargs:
                    path = _path_of(kwargs[n])
                    key = n
                    break
        if path is None:
            return original(*args, **kwargs)
        k = kind
        if kind == "h5":
            k = _h5_kind(args, kwargs, pos)
        elif kind == "h5pandas":
            k = _h5pandas_kind(args, kwargs, pos)
        if k in ("read", "readwrite"):
            vfs._track_read(path)
        if k in ("write", "readwrite"):
            vfs._track_write(path)
        new_path = _redirect(vfs, path, k)
        if new_path != path:
            if isinstance(key, int):
                args = args[:key] + (new_path,) + args[key + 1:]
            else:
                kwargs[key] = new_path
        # The library may also call os.stat/open on the path internally;
        # those are already recorded above, so suspend to avoid duplicates
        # being classified differently (e.g. a stat probe before the write).
        with vfs.suspended():
            return original(*args, **kwargs)
    wrapper.__flowbook_native_io__ = original
    return wrapper


def install_native_io(vfs) -> None:
    """Point the wrappers at ``vfs`` and wrap newly imported targets."""
    _state["vfs"] = vfs
    installed = _state["installed"]
    for mod_name, attr, kind, pos, names in _TARGETS:
        key = (mod_name, attr)
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        owner = mod
        parts = attr.split(".")
        try:
            for part in parts[:-1]:
                owner = getattr(owner, part)
            original = getattr(owner, parts[-1])
        except AttributeError:
            continue
        if getattr(original, "__flowbook_native_io__", None) is not None:
            continue            # still wrapped
        if isinstance(original, type):
            if getattr(original.__init__, "__flowbook_native_io__", None) is not None:
                continue
            # A class (h5py.File, ParquetFile, ParquetWriter): wrap __init__
            wrapped = _wrap_class(original, kind, pos, names)
        else:
            wrapped = _wrap(original, kind, pos, names, is_method=len(parts) > 1)
        try:
            setattr(owner, parts[-1], wrapped)
        except (AttributeError, TypeError):
            continue
        installed[key] = (owner, parts[-1], original)
        # pandas re-exports read_* at top level and in pandas.io.*; only the
        # top-level name (the one user code calls) is wrapped.


def _wrap_class(cls: type, kind: str, pos: int, names: Tuple[str, ...]):
    """Record the path given to a file class's constructor.

    Patches ``cls.__init__`` in place (keeping ``isinstance`` working) and
    returns the class itself.
    """
    orig_init = cls.__init__
    if getattr(orig_init, "__flowbook_native_io__", None) is not None:
        return cls
    # __init__(self, path, ...): the path is argument pos + 1
    wrapped_init = _wrap(orig_init, kind, pos + 1, names, is_method=True)
    try:
        cls.__init__ = wrapped_init
    except (AttributeError, TypeError):
        pass
    return cls


def uninstall_native_io() -> None:
    """Restore every wrapped entry point (tests)."""
    for (mod_name, attr), (owner, name, original) in list(_state["installed"].items()):
        current = getattr(owner, name, None)
        if isinstance(current, type):
            init = current.__init__
            base = getattr(init, "__flowbook_native_io__", None)
            if base is not None:
                try:
                    current.__init__ = base
                except (AttributeError, TypeError):
                    pass
        else:
            try:
                setattr(owner, name, original)
            except (AttributeError, TypeError):
                pass
    _state["installed"].clear()
    _state["vfs"] = None
