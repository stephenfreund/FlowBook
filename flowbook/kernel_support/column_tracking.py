"""
Column-level dependency tracking for DataFrames.

This module provides tracking of which DataFrame columns are read and written
during cell execution, using monkey-patching of pandas DataFrame methods.

The tracking works by:
1. Patching DataFrame methods (__getitem__, __setitem__, loc, iloc, etc.) ONCE at startup
2. Using activate()/deactivate() to enable/disable tracking per cell (~0.1µs)
3. Registering DataFrames lazily when accessed from namespace (no walking needed)
4. Resolving object IDs to variable paths after execution

This handles DataFrames at any nesting level: top-level, in dicts, lists, or object attributes.

Performance optimization (always-on pattern):
- Patches are installed once and never uninstalled during normal operation
- Per-cell overhead reduced from ~760µs to ~10-50µs (95% reduction)
- activate()/deactivate() just set/clear a thread-local pointer
- Lazy registration eliminates namespace walking at start/stop
"""

import ast
import inspect
import keyword
import re
import gc
import sys
import textwrap
import threading
import weakref
import types
from contextlib import contextmanager
import numpy as np
import pandas as pd
# pandas' own class, taken before a notebook can load cudf.pandas: afterwards the same
# import returns a proxy class, which has no __finalize__
from pandas.core.generic import NDFrame
from pandas._libs import lib
from typing import Dict, FrozenSet, Set, Iterable, Tuple, Optional, Generator, Any
from collections import defaultdict

from flowbook.util.output import log, error, timer
from flowbook.kernel_support import cudf_compat
from flowbook.kernel_support.object_keys import ObjectKeys

# Threshold for skipping large primitive lists/tuples during dataframe walks.
# Below this size, the overhead of checking isn't worth it.
_LARGE_CONTAINER_THRESHOLD = 1000

def _is_dataframe(obj) -> bool:
    """A pandas DataFrame, including a cudf.pandas proxy DataFrame.

    Proxy DataFrames are not instances of the real ``pd.DataFrame`` (the one
    imported before ``cudf.pandas.install()``), so isinstance alone misses
    them and their column reads and writes were never resolved to a name.
    """
    return isinstance(obj, pd.DataFrame) or cudf_compat._is_proxy_dataframe(obj)


def _is_series(obj) -> bool:
    """A pandas Series, including a cudf.pandas proxy Series."""
    return isinstance(obj, pd.Series) or cudf_compat._is_proxy_series(obj)


def _column_label_strings(key) -> list:
    """Normalize a column-label key to a list of string column names.

    The checkpoint diff reports DataFrame columns as ``str(label)``, so
    tracking must use the same normalization: with str-only guards,
    non-string labels (``df[0] = ...``, MultiIndex tuples) recorded no
    column write, and their diff-detected changes were misclassified as
    UNRECOVERABLE_MUTATION (audit M5).

    Returns [] for non-label keys: booleans (mask selections), None, and
    containers (Series/Index/list/slice are handled by the callers).
    """
    import numbers

    if isinstance(key, str):
        return [key]
    if isinstance(key, bool) or key is None:
        return []
    if isinstance(key, (numbers.Number, tuple)):
        return [str(key)]
    return []


def _column_label_strings_from_iterable(keys) -> list:
    """Flatten an iterable of labels (list / pd.Index) to string names."""
    out = []
    for k in keys:
        out.extend(_column_label_strings(k))
    return out


def _key_label_strings(key) -> list:
    """String column names selected by a ``df[key]`` key.

    Lists and Indexes (including cudf.pandas proxy Indexes, which are not
    instances of the real ``pd.Index``) are flattened; anything else goes
    through ``_column_label_strings``.
    """
    if isinstance(key, str):
        return [key]
    if isinstance(key, (list, pd.Index)):
        return _column_label_strings_from_iterable(key)
    if cudf_compat._is_proxy_index(key):
        return _column_label_strings_from_iterable(list(key))
    return _column_label_strings(key)


# Recording logic shared by the pandas DataFrame patches below and the
# cudf.pandas proxy DataFrame patches in cudf_compat, so both record the same
# reads, writes, dtype changes, deletions and provenance.

def _names_columns(key, df) -> bool:
    """Is ``key`` a list of column labels (as opposed to a row mask, a slice or a callable)?

    A frame selected that way has exactly the listed columns, whatever other
    columns the source has.
    """
    if not isinstance(key, (list, pd.Index, np.ndarray)) or isinstance(key, pd.MultiIndex):
        return False
    if any(isinstance(label, (bool, np.bool_)) for label in key):
        return False
    try:
        return all(label in df.columns for label in key)
    except TypeError:
        return False


def _record_df_getitem(tracker: "ColumnAccessTracker", df, key) -> None:
    """Record the column reads of ``df[key]``."""
    str_keys = _key_label_strings(key)
    if str_keys:
        tracker.record_read(tracker.key(df), str_keys)


def _record_df_setitem_before(tracker: "ColumnAccessTracker", df, key) -> dict:
    """Record the column writes of ``df[key] = ...``; returns pre-write dtypes.

    Uses df.dtypes[key] instead of df[key].dtype to avoid triggering the
    __getitem__ patch (which would record a spurious column read).
    """
    old_dtypes = {}
    if tracker._cell_id is not None:
        dtypes = df.dtypes
        if isinstance(key, str) and key in df.columns:
            old_dtypes[key] = dtypes[key]
        elif isinstance(key, list):
            for k in key:
                if isinstance(k, str) and k in df.columns:
                    old_dtypes[k] = dtypes[k]
    # Labels normalized via str, matching the diff's column naming
    str_keys = _key_label_strings(key)
    if str_keys:
        tracker.record_write(tracker.key(df), str_keys)
        # Record column provenance (first writer wins)
        if tracker._cell_id is not None:
            from flowbook.kernel_support.column_provenance import DataFrameProvenanceTracker
            for k in str_keys:
                DataFrameProvenanceTracker.record_column_write(df, k, tracker._cell_id)
    return old_dtypes


def _record_df_setitem_after(tracker: "ColumnAccessTracker", df, old_dtypes: dict) -> None:
    """Record dtype changes made by ``df[key] = ...``."""
    if tracker._cell_id is None or not old_dtypes:
        return
    from flowbook.kernel_support.column_provenance import DataFrameProvenanceTracker
    new_dtypes = df.dtypes
    for col, old_dt in old_dtypes.items():
        if col in df.columns and new_dtypes[col] != old_dt:
            DataFrameProvenanceTracker.record_dtype_change(df, col, tracker._cell_id)
            tracker.record_dtype_change(tracker.key(df), col)


def _record_df_delitem(tracker: "ColumnAccessTracker", df, key) -> None:
    """Record the column deletion of ``del df[key]``."""
    from flowbook.kernel_support.column_provenance import DataFrameProvenanceTracker
    for k in _column_label_strings(key):
        DataFrameProvenanceTracker.record_column_delete(df, k, tracker._cell_id)
        tracker.record_column_deletion(tracker.key(df), k)


# DataFrame methods that read the data of EVERY column. Each is patched with
# a wrapper that records all-column reads for tracked DataFrames.
# Shared by install and _restore_dataframe_methods — keep the two in sync by
# construction. FORMAL_DEVELOPMENT.md §8.3 enumerates this coverage; anything
# NOT listed here (and not covered by __getitem__/loc/iloc/structural
# tracking) produces only a binding-level Var read — a documented gap.
ALL_COL_READ_METHODS = (
    # Aggregations / whole-frame readers
    'sum', 'mean', 'std', 'var', 'min', 'max', 'median',
    'describe', 'corr', 'cov', 'quantile', 'nunique',
    'apply', 'to_numpy', 'to_dict', 'to_records',
    'agg', 'aggregate', 'transform', 'round', 'rank',
    'diff', 'shift', 'cumsum', 'cumprod', 'cummax', 'cummin',
    'isna', 'isnull', 'notna', 'notnull', 'count', 'mode',
    'all', 'any', 'prod', 'astype', 'clip',
    # Iteration readers
    'iterrows', 'itertuples',
    # Row selection through pandas' own .loc
    'truncate',
    # Results pandas does not link to their source
    'stack',
    # Numpy conversion (np.asarray(df), np.array(df), matplotlib, sklearn)
    '__array__',
    # Binary arithmetic (df * 2, df + other, ...)
    '__add__', '__radd__', '__sub__', '__rsub__',
    '__mul__', '__rmul__', '__truediv__', '__rtruediv__',
    '__floordiv__', '__rfloordiv__', '__mod__', '__rmod__',
    '__pow__', '__rpow__',
    # Element-wise comparisons (df == x, df > x, ...)
    '__eq__', '__ne__', '__lt__', '__le__', '__gt__', '__ge__',
    # Unary
    '__neg__', '__pos__', '__abs__', '__invert__',
    # Display and serialization read every column and reveal the column set
    # (T2): print/display, to_* writers, info, item iteration
    '__repr__', '_repr_html_', '_repr_latex_', 'to_string', 'to_html',
    'to_markdown', 'to_latex', 'to_csv', 'to_json', 'to_parquet', 'to_pickle',
    'to_excel', 'to_feather', 'to_hdf', 'to_sql', 'to_xml', 'to_orc', 'to_stata',
    'info', 'items', 'equals', 'compare', 'dot', 'memory_usage', 'value_counts',
)

# Methods handled by dedicated wrappers that would otherwise be in
# ALL_COL_READ_METHODS: eval/query record the names in the expression, and
# apply(axis=1) records the row fields its function reads (T3).
_EXPRESSION_METHODS = ('query', 'eval')

# Primitive immutable types - lists/tuples containing only these cannot
# contain DataFrames or Series, so we can skip iterating through them.
_PRIMITIVE_TYPES = frozenset({
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
})


def _is_primitive_list(lst: list) -> bool:
    """Check if all elements in a list are primitive types."""
    for item in lst:
        if type(item) not in _PRIMITIVE_TYPES:
            return False
    return True


def _is_primitive_tuple(t: tuple) -> bool:
    """Check if all elements in a tuple are primitive types."""
    for item in t:
        if type(item) not in _PRIMITIVE_TYPES:
            return False
    return True


# Thread-local storage for the active tracker
_thread_local = threading.local()


def _setattr_assigns_column(df, name) -> bool:
    """Whether pandas' NDFrame.__setattr__(df, name, v) assigns column name.

    Mirrors its branches: a real attribute, an internal name, a metadata name
    or an accessor is set as an attribute; otherwise an existing column is
    assigned (df[name] = v). Structural tracking is suspended: df._info_axis
    reads df.columns, which is pandas' lookup, not the cell's.
    """
    if not isinstance(name, str):
        return False
    try:
        object.__getattribute__(df, name)
        return False
    except AttributeError:
        pass
    if name in df._internal_names_set or name in df._metadata or name in df._accessors:
        return False
    from flowbook.kernel_support.structural_tracking import suspend_structural_tracking
    with suspend_structural_tracking():
        info = df._info_axis
        return info._can_hold_identifiers_and_holds_name(name) and name in info


@contextmanager
def _reads_suppressed(tracker: "ColumnAccessTracker", df):
    """Do not record reads of ``df`` (writes still recorded) in the block."""
    k = tracker.key(df)
    tracker._suppressed_ids[k] = tracker._suppressed_ids.get(k, 0) + 1
    try:
        yield
    finally:
        n = tracker._suppressed_ids.get(k, 1) - 1
        if n <= 0:
            tracker._suppressed_ids.pop(k, None)
        else:
            tracker._suppressed_ids[k] = n


_EXPR_KEYWORDS = frozenset(keyword.kwlist) | {"True", "False", "None"}


def _expression_names(expr) -> Tuple[Set[str], Set[str]]:
    """(names read, assignment targets) of a DataFrame.eval/query expression.

    Backtick-quoted names are column labels; ``@x`` are Python locals and
    quoted text is a literal, both skipped. A line ``t = ...`` assigns t.
    """
    if not isinstance(expr, str):
        return set(), set()
    reads: Set[str] = set()
    targets: Set[str] = set()
    for line in expr.splitlines():
        m = re.match(r"\s*(`[^`]+`|[A-Za-z_]\w*)\s*=(?!=)(.*)$", line)
        if m:
            targets.add(m.group(1).strip("`"))
            line = m.group(2)
        line = re.sub(r"'[^']*'|\"[^\"]*\"", " ", line)
        for quoted, name in re.findall(r"`([^`]+)`|(?<![\w.@])([A-Za-z_]\w*)", line):
            if quoted:
                reads.add(quoted)
            elif name not in _EXPR_KEYWORDS:
                reads.add(name)
    return reads, targets


def _apply_is_by_row(args, kwargs) -> bool:
    axis = kwargs.get("axis", args[1] if len(args) > 1 else 0)
    return axis in (1, "columns")


def _row_function_columns(args, kwargs, df) -> Optional[list]:
    """Columns a row-wise ``apply`` function reads, by static analysis.

    Returns the labels when every use of the function's row parameter is
    ``row['label']`` or ``row.label`` (label a column), else None: the caller
    then records a read of every column (the row Series exposes all of them).
    A row passed on to another function, iterated or reduced is "every column".
    """
    func = kwargs.get("func", args[0] if args else None)
    code = getattr(func, "__code__", None)
    if code is None or code.co_argcount < 1:
        return None
    param = code.co_varnames[0]
    try:
        src = textwrap.dedent(inspect.getsource(func))
        tree = ast.parse(src)
    except Exception:
        return None
    candidates = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.Lambda, ast.FunctionDef))
        and n.lineno == 1 and n.args.args and n.args.args[0].arg == param
        and (isinstance(n, ast.Lambda) or n.name == code.co_name)
    ]
    if not candidates:
        return None
    labels = {str(c) for c in df.columns}
    cols: Set[str] = set()
    for fn in candidates:
        parents = {}
        for node in ast.walk(fn):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        for node in ast.walk(fn):
            if not (isinstance(node, ast.Name) and node.id == param):
                continue
            if node is fn.args.args[0]:
                continue
            parent = parents.get(node)
            if (isinstance(parent, ast.Subscript) and parent.value is node
                    and isinstance(parent.slice, ast.Constant)
                    and isinstance(parent.slice.value, str)):
                cols.add(parent.slice.value)
            elif (isinstance(parent, ast.Attribute) and parent.value is node
                  and parent.attr in labels):
                cols.add(parent.attr)
            else:
                return None
    return sorted(cols)


def _setitem_target(key, df, extract) -> Tuple[list, bool]:
    """(columns, element-wise) for ``df.loc/iloc[key] = v``.

    Element-wise means the row part selects less than every row: the update
    keeps the other rows' values, so it reads the column as well as writing it
    (AUDIT-4, decision D-B).
    """
    if isinstance(key, tuple) and len(key) >= 2:
        rows = key[0]
        cols = extract(key, df)
    else:
        rows = key
        cols = [str(c) for c in df.columns]
    full = isinstance(rows, slice) and rows == slice(None)
    return [str(c) for c in cols], not full


# What a cell had written of a DataFrame when it read the frame's column set:
# (columns written or deleted, whether its column set or a dtype changed).
# Kept per frame as the meet over all its Cols(d) reads, so NoReadAndWrite can
# tell a read that saw the cell's own writes from one that came before them
# (FORMAL_DEVELOPMENT.md §3.2, 3.13).
WrittenNote = Tuple[FrozenSet[str], bool]
NOTHING_WRITTEN: WrittenNote = (frozenset(), False)


def meet_written(prev: Optional[WrittenNote], cur: WrittenNote) -> WrittenNote:
    """What was written at both reads (prev None: cur is the first read)."""
    if prev is None:
        return cur
    return prev[0] & cur[0], prev[1] and cur[1]


class ColumnAccessTracker:
    """Tracks DataFrame column access via monkey-patching.

    Uses an always-on pattern for performance:
    - Patches are installed once at first use (class-level)
    - activate()/deactivate() control which tracker instance receives events
    - Lazy registration: DataFrames are registered when accessed from namespace
    """

    # Class-level flag to suspend tracking globally (for deepcopy operations)
    _suspended = False

    # Class-level tracking of patch state to prevent double-patching across instances
    _patches_installed = False
    _class_original_methods: Dict[str, Any] = {}

    @classmethod
    def _get_active_tracker(cls) -> Optional['ColumnAccessTracker']:
        """Get the currently active tracker (if any)."""
        return getattr(_thread_local, 'column_tracker', None)

    @classmethod
    def _set_active_tracker(cls, tracker: Optional['ColumnAccessTracker']) -> None:
        """Set the currently active tracker."""
        _thread_local.column_tracker = tracker

    def __init__(self, namespace_ref: Optional[dict] = None):
        # All *_by_id / _id_to_path maps are keyed by ObjectKeys tokens, not id():
        # an object's address can be reused within a cell (see object_keys.py).
        self._keys = ObjectKeys()
        self._reads_by_id: Dict[int, Set[str]] = defaultdict(set)
        self._writes_by_id: Dict[int, Set[str]] = defaultdict(set)
        # Columns whose only reads-before-writes were the membership test of a
        # pandas attribute assignment (df.c = v on an existing column c), with
        # a weak reference to the frame (see record_membership_probe())
        self._probe_reads_by_id: Dict[int, Set[str]] = defaultdict(set)
        self._probe_frames: Dict[int, Any] = {}
        self._id_to_path: Dict[int, str] = {}
        self._original_methods: Dict[str, Any] = {}
        self._installed = False
        # Reference to namespace for lazy fallback walk in resolve_to_paths()
        self._namespace_ref = namespace_ref
        # Mapping from GroupBy object id -> source DataFrame id
        # Used for cudf compatibility where gb.obj may not be accessible
        self._groupby_to_df: Dict[int, int] = {}
        # Current cell ID (set during activate, used for column provenance)
        self._cell_id: Optional[str] = None
        # Structural mutation tracking (recorded at operation time)
        self._row_mutations_by_id: Set[int] = set()
        self._index_mutations_by_id: Set[int] = set()
        self._dtype_changes_by_id: Dict[int, Set[str]] = defaultdict(set)
        self._column_deletions_by_id: Dict[int, Set[str]] = defaultdict(set)
        # Frames whose column SET was read (whole-frame readers: print,
        # reductions, to_*): Cols(d) reads (T2)
        self._cols_reads_by_id: Set[int] = set()
        # Per frame with a Cols(d) read: what the cell had already written of it
        # at every such read (meet_written)
        self._cols_read_after: Dict[int, WrittenNote] = {}
        # Frames whose column set this cell changed in place (rename of columns,
        # ...): Cols(d) writes (CR-3)
        self._cols_writes_by_id: Set[int] = set()
        # Derived frame key -> [(source key, source column labels)]. Filled from
        # NDFrame.__finalize__, which pandas calls on (almost) every result
        # computed from another frame. A read of a derived frame is a read of
        # its sources (T1).
        self._derived: Dict[int, list] = {}
        # Derived frames selected by a list of column labels (d[cols],
        # d.loc[rows, cols], d.groupby(k)[cols].mean()): the list
        # fixes their column set, so reading it is not a read of the source's.
        self._columns_chosen: Set[int] = set()
        # Derived frame key -> [(source key, source columns the result holds,
        # does it depend on the source's column set)], as of the derivation:
        # what the cell reads if the derived frame outlives it
        self._contents: Dict[int, list] = {}
        # Frame key -> columns read while they did not exist (created by a
        # row-wise update, d.loc[rows, 'new'] = v)
        self._absent_columns_by_id: Dict[int, Set[str]] = {}
        # Frame key -> depth: reads of these frames are not recorded (pandas
        # internals of attribute assignment, eval/query, row-wise apply),
        # although writes still are
        self._suppressed_ids: Dict[int, int] = {}

    def set_namespace_ref(self, namespace_ref: dict) -> None:
        """Set the namespace reference for lazy fallback walks."""
        self._namespace_ref = namespace_ref

    def _ensure_patches_installed(self) -> None:
        """Ensure patches are installed (idempotent, first call only)."""
        if ColumnAccessTracker._patches_installed:
            return
        with timer(key="tracking:patch_dataframe_methods", message="Patch DataFrame methods"):
            self._patch_dataframe_methods()
        ColumnAccessTracker._patches_installed = True
        # Install cudf tracking if available (all cudf logic in cudf_compat)
        with timer(key="tracking:cudf_install", message="Install cudf tracking"):
            from flowbook.kernel_support import cudf_compat
            cudf_compat.install_cudf_tracking(self)

    def activate(self, cell_id: Optional[str] = None) -> None:
        """Activate this tracker instance for the current thread.

        This makes this tracker the active one that receives column access events.
        Very fast (~0.1µs) - just sets a thread-local pointer.

        Args:
            cell_id: The ID of the cell being executed. Used for column
                provenance tracking (recording which cell created each column).
        """
        self._cell_id = cell_id
        self._ensure_patches_installed()
        # cudf.pandas may be loaded after the patches were installed (e.g.
        # `%load_ext cudf.pandas` in a cell); its proxy classes are patched
        # the first time they exist.
        cudf_compat.ensure_cudf_pandas_proxy_tracking()
        ColumnAccessTracker._set_active_tracker(self)

    def deactivate(self) -> None:
        """Deactivate this tracker instance.

        Very fast (~0.1µs) - just clears the thread-local pointer.
        Does NOT uninstall patches (they stay installed for next cell).
        """
        if ColumnAccessTracker._get_active_tracker() is self:
            ColumnAccessTracker._set_active_tracker(None)
        self._cell_id = None

    def install(self) -> None:
        """Monkey-patch DataFrame methods to track column access.

        For backward compatibility. Prefer activate() for new code.
        """
        if self._installed:
            return
        # Use class-level check to prevent double-patching across instances
        if not ColumnAccessTracker._patches_installed:
            with timer(key="tracking:patch_dataframe_methods", message="Patch DataFrame methods"):
                self._patch_dataframe_methods()
            ColumnAccessTracker._patches_installed = True
            # Install cudf tracking if available (all cudf logic in cudf_compat)
            with timer(key="tracking:cudf_install", message="Install cudf tracking"):
                from flowbook.kernel_support import cudf_compat
                cudf_compat.install_cudf_tracking(self)
        else:
            # Patches already installed by another instance - just copy the originals
            self._original_methods = ColumnAccessTracker._class_original_methods.copy()
        self._installed = True
        # Also activate this tracker
        ColumnAccessTracker._set_active_tracker(self)

    def uninstall(self) -> None:
        """Restore original DataFrame methods.

        NOTE: In normal operation, patches are never uninstalled (they persist
        across cells for performance). This method is primarily for testing.
        """
        if not self._installed:
            return

        # Deactivate this tracker
        self.deactivate()

        # Uninstall cudf tracking if available (all cudf logic in cudf_compat)
        from flowbook.kernel_support import cudf_compat
        cudf_compat.uninstall_cudf_tracking()

        # Only restore if we have the original methods stored
        if self._original_methods:
            self._restore_dataframe_methods()
            ColumnAccessTracker._patches_installed = False
            ColumnAccessTracker._class_original_methods.clear()
        self._installed = False

    def key(self, obj) -> int:
        """The tracking key of obj for this cell (use instead of id(obj))."""
        return self._keys.key(obj)

    def register_df(self, df: pd.DataFrame, path: str) -> None:
        """Register a DataFrame with its namespace path.

        The first path wins within a cell: after ``d = df`` the frame stays
        registered as ``df``, so reads through the in-cell alias ``d`` are
        reads of ``df`` (T1). (``d`` is written by the cell, so reads resolved
        to it would be discarded.)
        """
        self._id_to_path.setdefault(self.key(df), path)

    def is_tracked(self, df_id: int) -> bool:
        """True if reads of this frame reach a namespace variable: registered,
        or derived (transitively) from a registered frame."""
        return df_id in self._id_to_path or df_id in self._derived

    def record_derivation(self, result, sources) -> None:
        """Record that ``result`` was computed from the frames in ``sources``."""
        entries = []
        for src in sources:
            if isinstance(src, pd.DataFrame) and src is not result:
                k = self.key(src)
                if self.is_tracked(k):
                    entries.append((k, frozenset(str(c) for c in src.columns)))
        if entries:
            rk = self.key(result)
            if rk not in self._id_to_path:
                self._derived.setdefault(rk, []).extend(entries)
                held = {str(c) for c in result.columns}
                for k, src_cols in entries:
                    # A label no source has (a suffix, an aggregate) may come
                    # from any column
                    known = set().union(*(cols for _k, cols in entries))
                    columns = src_cols if held - known else held & src_cols
                    written = self._writes_by_id.get(k, ())
                    self._contents.setdefault(rk, []).append(
                        (k, frozenset(columns).difference(written), self._written_so_far(k)))

    def record_kept_frames(self) -> None:
        """Called when the cell ends: a derived frame that is still alive
        (``r = d[d.x > 1]``, also inside a container or object) holds the values
        of its sources' columns, so computing it read them and, unless its
        columns were chosen by label, the sources' column sets. A temporary
        (``d[mask]['a'].mean()``) is gone by now and reads only what was used."""
        if ColumnAccessTracker._suspended:
            return
        kept = self._kept_frames()
        if kept and self._namespace_ref is not None:
            bound = {self._keys.lookup(v) for v in list(dict.values(self._namespace_ref))
                     if isinstance(v, pd.DataFrame)}
            if not kept <= bound:
                gc.collect()  # not bound to a variable: may be garbage in a cycle
                kept = self._kept_frames()
        for rk in kept:
            self._read_contents(rk, None, set())

    def _kept_frames(self) -> Set[int]:
        return {k for k in self._contents if self._keys.is_alive(k)}

    def _read_contents(self, rk: int, wanted: Optional[Set[str]], seen: set) -> None:
        """Record what the derived frame ``rk`` took from its sources: all of
        it, or only the columns ``wanted`` by a frame derived from it."""
        if rk in seen or rk in self._columns_chosen:
            return  # the selection by label has recorded its reads
        seen.add(rk)
        for src, columns, note in self._contents.get(rk, ()):
            if wanted is not None and wanted <= columns:
                columns = wanted
            self._reads_by_id[src].update(columns)
            # Deriving the frame read the source's column set; after the cell's
            # own column writes that read observed them (note, taken then)
            self._note_cols_read(src, note)
            self._read_contents(src, set(columns), seen)

    def record_read(self, df_id: int, columns: Iterable[str], _seen=None) -> None:
        """Record column reads for a DataFrame by ID.

        Reads of a derived frame are also reads of its sources: a column the
        source has is read by name, any other column (a merge suffix, a
        transposed label, an aggregate) reads every source column.
        """
        if ColumnAccessTracker._suspended or df_id in self._suppressed_ids:
            return
        written = self._writes_by_id[df_id]
        # Only reads before writes count (and propagate to sources)
        columns = [c for c in columns if c not in written]
        probes = self._probe_reads_by_id.get(df_id)
        for col in columns:
            self._reads_by_id[df_id].add(col)
            if probes:
                probes.discard(col)  # a real read of the values
        sources = self._derived.get(df_id)
        if sources and columns:
            seen = _seen or set()
            if df_id in seen:
                return
            seen.add(df_id)
            for src_id, src_cols in sources:
                mapped = set()
                for col in columns:
                    mapped |= {str(col)} if str(col) in src_cols else set(src_cols)
                if mapped:
                    self.record_read(src_id, mapped, seen)

    def record_membership_probe(self, df, col: str) -> None:
        """Record the read of ``df.col = v`` for an existing column col.

        pandas' NDFrame.__setattr__ looks the name up (getattr -> df[col]) only
        to decide whether to assign the column or set a plain attribute, then
        overwrites the whole column. The cell depends on whether col is a
        column, not on its values. Recorded as a column read-before-write (so
        ordering and staleness see it), and also as a probe unless the cell
        read col's values before.
        """
        df_id = self.key(df)
        if ColumnAccessTracker._suspended or df_id in self._suppressed_ids:
            return
        if col in self._writes_by_id[df_id]:
            return
        if col not in self._reads_by_id[df_id] or col in self._probe_reads_by_id[df_id]:
            self._probe_reads_by_id[df_id].add(col)
            try:
                self._probe_frames[df_id] = weakref.ref(df)
            except TypeError:
                self._probe_frames[df_id] = lambda df=df: df
        self._reads_by_id[df_id].add(col)

    def resolve_membership_probes_to_paths(self) -> Dict[str, Set[str]]:
        """Probe-only column reads whose column still exists, keyed by path.

        If col is still a column of the frame when the cell ends, a rerun's
        df.col = v finds it too and takes the same branch (assign the column):
        the probe observed the same on both runs, so NoReadAndWrite does not
        count it (FORMAL_DEVELOPMENT.md §3.2). Call after resolve_to_paths().
        """
        result: Dict[str, Set[str]] = {}
        for df_id, cols in self._probe_reads_by_id.items():
            if not cols or df_id not in self._id_to_path:
                continue
            ref = self._probe_frames.get(df_id)
            df = ref() if ref is not None else None
            if df is None:
                continue
            from flowbook.kernel_support.structural_tracking import suspend_structural_tracking
            with suspend_structural_tracking():
                still = {c for c in cols if c in df._info_axis}
            if still:
                path = self._id_to_path[df_id]
                result[path] = result.get(path, set()) | still
        return result

    def record_update_read(self, df, columns: Iterable[str]) -> None:
        """The read part of updating some rows of ``columns``. A column the
        update creates is read too (on a rerun, the rows not selected keep
        their values), but as absent: no earlier cell has to define it."""
        df_id = self.key(df)
        existing = {str(c) for c in df.columns}
        self.record_read(df_id, [c for c in columns if c in existing])
        if ColumnAccessTracker._suspended or df_id in self._suppressed_ids:
            return
        new = {c for c in columns if c not in existing} - self._writes_by_id[df_id]
        if new:
            self._reads_by_id[df_id] |= new
            self._absent_columns_by_id.setdefault(df_id, set()).update(new)

    def resolve_absent_columns_to_paths(self) -> Dict[str, Set[str]]:
        return {self._id_to_path[k]: set(v) for k, v in self._absent_columns_by_id.items() if k in self._id_to_path}

    def _written_so_far(self, k: int) -> WrittenNote:
        cols = self._writes_by_id.get(k)
        deleted = self._column_deletions_by_id.get(k)
        written = frozenset(cols or ()) | frozenset(deleted or ()) if (cols or deleted) else frozenset()
        return written, (k in self._cols_writes_by_id or bool(self._dtype_changes_by_id.get(k)))

    def written_so_far(self, df) -> WrittenNote:
        """What this cell has written of ``df`` so far (see WrittenNote)."""
        k = self._keys.lookup(df)
        return NOTHING_WRITTEN if k is None else self._written_so_far(k)

    def _note_cols_read(self, df_id: int, note: WrittenNote) -> None:
        """A Cols(d) read of frame df_id, made when the cell had written note."""
        self._cols_reads_by_id.add(df_id)
        self._cols_read_after[df_id] = meet_written(self._cols_read_after.get(df_id), note)

    def resolve_cols_read_after_to_paths(self) -> Dict[str, WrittenNote]:
        """For each path with a Cols(d) read: what the cell had written of the
        frame at every such read. Call after resolve_to_paths()."""
        out: Dict[str, WrittenNote] = {}
        for k in self._cols_reads_by_id:
            path = self._id_to_path.get(k)
            if path is not None:
                out[path] = meet_written(out.get(path), self._cols_read_after.get(k, NOTHING_WRITTEN))
        return out

    def wrote_columns(self, df) -> bool:
        """Has this cell already written a column, or the column set, of ``df``?"""
        k = self._keys.lookup(df)
        if k is None:
            return False
        return bool(self._writes_by_id.get(k)) or k in self._cols_writes_by_id

    def record_whole_read(self, df) -> None:
        """A read of every column and of the column set (Cols(d)) of ``df``."""
        if ColumnAccessTracker._suspended:
            return
        df_id = self.key(df)
        if not self.is_tracked(df_id) or df_id in self._suppressed_ids:
            return
        self.record_read(df_id, [str(c) for c in df.columns])
        self._mark_cols_read(df_id, set())

    def record_columns_chosen(self, result) -> None:
        """``result`` was selected by a list of column labels."""
        if not ColumnAccessTracker._suspended and isinstance(result, pd.DataFrame):
            self._columns_chosen.add(self.key(result))

    def record_cols_read(self, df) -> None:
        """A read of the column set (Cols(d)) of ``df``."""
        df_id = self.key(df)
        if not ColumnAccessTracker._suspended and self.is_tracked(df_id) and df_id not in self._suppressed_ids:
            self._mark_cols_read(df_id, set())

    def _mark_cols_read(self, df_id: int, seen: set) -> None:
        if df_id in seen:
            return
        seen.add(df_id)
        # Always a Cols(d) read (for staleness and ordering). If the cell had
        # already written columns of d, the note lets NoReadAndWrite skip the
        # pairs with those writes (3.13: ``df['c'] = ...; df.head()``).
        self._note_cols_read(df_id, self._written_so_far(df_id))
        if self._writes_by_id.get(df_id) or df_id in self._cols_writes_by_id:
            # its column set is (partly) this cell's own result: the sources it
            # was derived from are not followed
            return
        if df_id in self._columns_chosen:
            return
        for src_id, _cols in self._derived.get(df_id, ()):
            self._mark_cols_read(src_id, seen)

    def record_cols_write(self, df_id: int) -> None:
        """The column set of a frame changed in place (Cols(d) write)."""
        if ColumnAccessTracker._suspended:
            return
        self._cols_writes_by_id.add(df_id)

    def resolve_cols_reads_to_paths(self) -> Set[str]:
        return {self._id_to_path[k] for k in self._cols_reads_by_id if k in self._id_to_path}

    def resolve_cols_writes_to_paths(self) -> Set[str]:
        return {self._id_to_path[k] for k in self._cols_writes_by_id if k in self._id_to_path}

    def record_write(self, df_id: int, columns: Iterable[str]) -> None:
        """Record column writes for a DataFrame by ID."""
        if ColumnAccessTracker._suspended:
            return
        for col in columns:
            self._writes_by_id[df_id].add(col)

    def resolve_to_paths(self) -> Dict[str, Set[str]]:
        """Convert id-based tracking to path-based column_rbw.

        Returns a dict mapping variable paths to sets of columns that were
        read-before-write. Includes entries for DataFrames that had column
        writes but no reads (with empty sets), so callers can distinguish
        "write-only DataFrame" from "untracked DataFrame".

        If there are unregistered DataFrame IDs (e.g., nested DataFrames not
        accessed via namespace), performs a lazy walk to resolve their paths.
        """
        result: Dict[str, Set[str]] = {}

        # Get all DataFrame IDs that had any column activity
        all_df_ids = set(self._reads_by_id.keys()) | set(self._writes_by_id.keys())

        # Check if any IDs are unregistered
        unregistered_ids = all_df_ids - set(self._id_to_path.keys())
        if unregistered_ids and self._namespace_ref is not None:
            # Lazy walk to find paths for unregistered DataFrames
            # This happens rarely (only for nested DataFrames not accessed via namespace)
            for path, df in walk_dataframes(self._namespace_ref):
                k = self._keys.lookup(df)  # identity: only objects seen this cell have a key
                if k in unregistered_ids:
                    self._id_to_path[k] = path

        for df_id in all_df_ids:
            if df_id not in self._id_to_path:
                continue  # Still unresolved (deleted DataFrame?)

            path = self._id_to_path[df_id]
            read_cols = self._reads_by_id.get(df_id, set())

            # record_read() already ensures only reads-before-writes are recorded
            # (it checks if column was already written before adding to reads)
            # So _reads_by_id already contains the correct RBW set - no subtraction needed
            result[path] = read_cols.copy()

        return result

    def resolve_writes_to_paths(self) -> Dict[str, Set[str]]:
        """Convert id-based tracking to path-based column writes.

        Returns a dict mapping variable paths to sets of columns that were
        written during cell execution.
        """
        result: Dict[str, Set[str]] = {}

        for df_id, written_cols in self._writes_by_id.items():
            if df_id not in self._id_to_path:
                continue
            if written_cols:  # Only include if there were actual writes
                path = self._id_to_path[df_id]
                result[path] = written_cols.copy()

        return result

    # --- Structural mutation recording ---

    def record_row_mutation(self, df_id: int) -> None:
        """Record that a DataFrame had rows added or removed."""
        self._row_mutations_by_id.add(df_id)

    def record_index_mutation(self, df_id: int) -> None:
        """Record that a DataFrame had its index mutated."""
        self._index_mutations_by_id.add(df_id)

    def record_dtype_change(self, df_id: int, column: str) -> None:
        """Record that a DataFrame column's dtype changed."""
        self._dtype_changes_by_id[df_id].add(column)

    def record_column_deletion(self, df_id: int, column: str) -> None:
        """Record that a column was deleted from a DataFrame."""
        self._column_deletions_by_id[df_id].add(column)

    def resolve_row_mutations_to_paths(self) -> Set[str]:
        """Convert id-based row mutations to variable paths."""
        result: Set[str] = set()
        for df_id in self._row_mutations_by_id:
            if df_id in self._id_to_path:
                result.add(self._id_to_path[df_id])
        return result

    def resolve_index_mutations_to_paths(self) -> Set[str]:
        """Convert id-based index mutations to variable paths."""
        result: Set[str] = set()
        for df_id in self._index_mutations_by_id:
            if df_id in self._id_to_path:
                result.add(self._id_to_path[df_id])
        return result

    def resolve_dtype_changes_to_paths(self) -> Dict[str, Set[str]]:
        """Convert id-based dtype changes to variable path → column sets."""
        result: Dict[str, Set[str]] = {}
        for df_id, cols in self._dtype_changes_by_id.items():
            if df_id in self._id_to_path and cols:
                result[self._id_to_path[df_id]] = cols.copy()
        return result

    def resolve_column_deletions_to_paths(self) -> Dict[str, Set[str]]:
        """Convert id-based column deletions to variable path → column sets."""
        result: Dict[str, Set[str]] = {}
        for df_id, cols in self._column_deletions_by_id.items():
            if df_id in self._id_to_path and cols:
                result[self._id_to_path[df_id]] = cols.copy()
        return result

    def reset(self) -> None:
        """Reset tracking for new cell execution."""
        self._reads_by_id.clear()
        self._writes_by_id.clear()
        self._probe_reads_by_id.clear()
        self._probe_frames.clear()
        self._id_to_path.clear()
        self._keys.reset()
        self._groupby_to_df.clear()
        self._row_mutations_by_id.clear()
        self._index_mutations_by_id.clear()
        self._dtype_changes_by_id.clear()
        self._column_deletions_by_id.clear()
        self._cols_reads_by_id.clear()
        self._cols_read_after.clear()
        self._cols_writes_by_id.clear()
        self._derived.clear()
        self._columns_chosen.clear()
        self._contents.clear()
        self._absent_columns_by_id.clear()
        self._suppressed_ids.clear()

        # Reset cudf tracking state (all cudf logic in cudf_compat)
        from flowbook.kernel_support import cudf_compat
        cudf_compat.reset_cudf_tracking()

    def _patch_dataframe_methods(self) -> None:
        """Apply monkey-patches to DataFrame and related classes.

        IMPORTANT: These patches use ColumnAccessTracker._get_active_tracker() to
        look up the active tracker from thread-local storage. This allows the patches
        to stay installed permanently while different tracker instances are activated
        for different cell executions.
        """
        # Note: We don't use `self` for tracking in wrappers - instead we look up
        # the active tracker dynamically. This enables the always-on pattern.

        # ========== DataFrame.__getitem__ ==========
        self._original_methods['DataFrame.__getitem__'] = pd.DataFrame.__getitem__
        original_df_getitem = self._original_methods['DataFrame.__getitem__']

        def tracked_df_getitem(df: pd.DataFrame, key):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None:
                _record_df_getitem(tracker, df, key)
            result = original_df_getitem(df, key)
            if tracker is not None and _names_columns(key, df):
                tracker.record_columns_chosen(result)
            return result

        pd.DataFrame.__getitem__ = tracked_df_getitem

        # ========== DataFrame.__setitem__ ==========
        self._original_methods['DataFrame.__setitem__'] = pd.DataFrame.__setitem__
        original_df_setitem = self._original_methods['DataFrame.__setitem__']

        def tracked_df_setitem(df: pd.DataFrame, key, value):
            tracker = ColumnAccessTracker._get_active_tracker()
            old_dtypes = None
            if tracker is not None:
                old_dtypes = _record_df_setitem_before(tracker, df, key)
            result = original_df_setitem(df, key, value)
            if tracker is not None:
                _record_df_setitem_after(tracker, df, old_dtypes)
            return result

        pd.DataFrame.__setitem__ = tracked_df_setitem

        # ========== DataFrame.__delitem__ ==========
        self._original_methods['DataFrame.__delitem__'] = pd.DataFrame.__delitem__
        original_df_delitem = self._original_methods['DataFrame.__delitem__']

        def tracked_df_delitem(df: pd.DataFrame, key):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None:
                _record_df_delitem(tracker, df, key)
            return original_df_delitem(df, key)

        pd.DataFrame.__delitem__ = tracked_df_delitem

        # ========== DataFrame.insert ==========
        self._original_methods['DataFrame.insert'] = pd.DataFrame.insert
        original_df_insert = self._original_methods['DataFrame.insert']

        def tracked_df_insert(df: pd.DataFrame, loc, column, value, allow_duplicates=False):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None:
                # insert() depends on whether the column already exists (it raises,
                # or with allow_duplicates adds a second copy), so it reads the
                # column before writing it: an absent read if it is new.
                from flowbook.kernel_support.structural_tracking import suspend_structural_tracking
                with suspend_structural_tracking():
                    tracker.record_update_read(df, _column_label_strings(column))
                for col_name in _column_label_strings(column):
                    tracker.record_write(tracker.key(df), [col_name])
                    if tracker._cell_id is not None:
                        from flowbook.kernel_support.column_provenance import DataFrameProvenanceTracker
                        DataFrameProvenanceTracker.record_column_write(df, col_name, tracker._cell_id)
            return original_df_insert(df, loc, column, value, allow_duplicates=allow_duplicates)

        pd.DataFrame.insert = tracked_df_insert

        # ========== DataFrame.assign ==========
        # Note: assign() returns a NEW DataFrame, it does NOT modify the original.
        # So we don't record any writes to the original DataFrame.
        self._original_methods['DataFrame.assign'] = pd.DataFrame.assign
        original_assign = self._original_methods['DataFrame.assign']

        def tracked_assign(df: pd.DataFrame, **kwargs):
            # assign() returns a new DataFrame - no writes to original
            return original_assign(df, **kwargs)

        pd.DataFrame.assign = tracked_assign

        # ========== DataFrame.drop ==========
        self._original_methods['DataFrame.drop'] = pd.DataFrame.drop
        original_drop = self._original_methods['DataFrame.drop']

        def tracked_drop(df: pd.DataFrame, labels=None, *, axis=0, index=None,
                         columns=None, level=None, inplace=False, errors='raise'):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None and columns is not None:
                # Track column drops as reads (need to know what columns exist)
                cols = [columns] if isinstance(columns, str) else list(columns)
                tracker.record_read(tracker.key(df), cols)

            # Snapshot state for provenance detection on inplace drops
            pre_len = None
            pre_cols = None
            if inplace and tracker is not None and tracker._cell_id is not None:
                pre_len = len(df)
                pre_cols = set(str(c) for c in df.columns)

            result = original_drop(df, labels=labels, axis=axis, index=index,
                                   columns=columns, level=level, inplace=inplace, errors=errors)

            if pre_len is not None:
                from flowbook.kernel_support.column_provenance import DataFrameProvenanceTracker
                cell_id = tracker._cell_id
                # Row drop provenance
                if len(df) != pre_len:
                    DataFrameProvenanceTracker.record_row_mutation(df, cell_id)
                    tracker.record_row_mutation(tracker.key(df))
                # Column deletion provenance
                post_cols = set(str(c) for c in df.columns)
                for col in pre_cols - post_cols:
                    DataFrameProvenanceTracker.record_column_delete(df, col, cell_id)
                    tracker.record_column_deletion(tracker.key(df), col)

            return result

        pd.DataFrame.drop = tracked_drop

        # ========== DataFrame.groupby ==========
        self._original_methods['DataFrame.groupby'] = pd.DataFrame.groupby
        original_groupby = self._original_methods['DataFrame.groupby']

        def tracked_groupby(df: pd.DataFrame, by=None, *args, **kwargs):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None and by is not None:
                # Track groupby columns as reads
                if isinstance(by, str):
                    tracker.record_read(tracker.key(df), [by])
                elif isinstance(by, list):
                    str_keys = _column_label_strings_from_iterable(by)
                    if str_keys:
                        tracker.record_read(tracker.key(df), str_keys)
            result = original_groupby(df, by=by, *args, **kwargs)
            # Store mapping from GroupBy -> DataFrame for cudf compatibility
            if tracker is not None:
                tracker._groupby_to_df[tracker.key(result)] = tracker.key(df)
            return result

        pd.DataFrame.groupby = tracked_groupby

        # ========== _LocIndexer.__getitem__ ==========
        try:
            from pandas.core.indexing import _LocIndexer
            self._original_methods['_LocIndexer.__getitem__'] = _LocIndexer.__getitem__
            original_loc_getitem = self._original_methods['_LocIndexer.__getitem__']

            def tracked_loc_getitem(loc_indexer, key):
                _record_indexer_getitem(loc_indexer, key, positional=False)
                tracker = ColumnAccessTracker._get_active_tracker()
                result = original_loc_getitem(loc_indexer, key)
                if (tracker is not None and isinstance(key, tuple) and len(key) == 2
                        and isinstance(loc_indexer.obj, pd.DataFrame)
                        and _names_columns(key[1], loc_indexer.obj)):
                    tracker.record_columns_chosen(result)
                return result

            _LocIndexer.__getitem__ = tracked_loc_getitem
        except (ImportError, AttributeError):
            pass  # pandas version doesn't have this

        # ========== _LocIndexer.__setitem__ ==========
        try:
            from pandas.core.indexing import _LocIndexer
            self._original_methods['_LocIndexer.__setitem__'] = _LocIndexer.__setitem__
            original_loc_setitem = self._original_methods['_LocIndexer.__setitem__']

            def tracked_loc_setitem(loc_indexer, key, value):
                tracker = ColumnAccessTracker._get_active_tracker()
                pre_len = None
                if tracker is not None:
                    df = loc_indexer.obj
                    if isinstance(df, pd.DataFrame):
                        columns, elementwise = _setitem_target(key, df, _extract_columns_from_loc_key)
                        labels = _assigned_labels(key)
                        if labels is not None:
                            columns = labels
                        elif _indexer_reads(key, df, positional=False)[1]:
                            tracker.record_cols_read(df)
                        if columns:
                            if elementwise:
                                tracker.record_update_read(df, columns)
                            tracker.record_write(tracker.key(df), columns)
                        if tracker._cell_id is not None:
                            pre_len = len(df)
                    del df  # pandas 2.x's chained-assignment check is sys.getrefcount(self.obj) <= 2; don't pin a third ref
                original_loc_setitem(loc_indexer, key, value)
                if pre_len is not None:
                    df = loc_indexer.obj
                    if len(df) != pre_len:
                        from flowbook.kernel_support.column_provenance import DataFrameProvenanceTracker
                        DataFrameProvenanceTracker.record_row_mutation(df, tracker._cell_id)
                        tracker.record_row_mutation(tracker.key(df))

            _LocIndexer.__setitem__ = tracked_loc_setitem
        except (ImportError, AttributeError):
            pass

        # ========== _iLocIndexer.__getitem__ ==========
        try:
            from pandas.core.indexing import _iLocIndexer
            self._original_methods['_iLocIndexer.__getitem__'] = _iLocIndexer.__getitem__
            original_iloc_getitem = self._original_methods['_iLocIndexer.__getitem__']

            def tracked_iloc_getitem(iloc_indexer, key):
                _record_indexer_getitem(iloc_indexer, key, positional=True)
                return original_iloc_getitem(iloc_indexer, key)

            _iLocIndexer.__getitem__ = tracked_iloc_getitem
        except (ImportError, AttributeError):
            pass

        # ========== _iLocIndexer.__setitem__ ==========
        try:
            from pandas.core.indexing import _iLocIndexer
            self._original_methods['_iLocIndexer.__setitem__'] = _iLocIndexer.__setitem__
            original_iloc_setitem = self._original_methods['_iLocIndexer.__setitem__']

            def tracked_iloc_setitem(iloc_indexer, key, value):
                tracker = ColumnAccessTracker._get_active_tracker()
                if tracker is not None:
                    df = iloc_indexer.obj
                    if isinstance(df, pd.DataFrame):
                        columns, elementwise = _setitem_target(key, df, _extract_columns_from_iloc_key)
                        tracker.record_cols_read(df)
                        if columns:
                            if elementwise:
                                tracker.record_read(tracker.key(df), columns)
                            tracker.record_write(tracker.key(df), columns)
                    del df  # pandas 2.x's chained-assignment check is sys.getrefcount(self.obj) <= 2; don't pin a third ref
                return original_iloc_setitem(iloc_indexer, key, value)

            _iLocIndexer.__setitem__ = tracked_iloc_setitem
        except (ImportError, AttributeError):
            pass

        # ========== DataFrame.merge ==========
        self._original_methods['DataFrame.merge'] = pd.DataFrame.merge
        original_merge = self._original_methods['DataFrame.merge']

        def tracked_merge(df: pd.DataFrame, right, how='inner', on=None,
                          left_on=None, right_on=None, left_index=False,
                          right_index=False, sort=False, suffixes=('_x', '_y'),
                          copy=lib.no_default, indicator=False, validate=None):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None:
                # Track columns read from left DataFrame (self)
                if on is not None:
                    cols = [on] if isinstance(on, str) else list(on)
                    tracker.record_read(tracker.key(df), cols)
                if left_on is not None:
                    cols = [left_on] if isinstance(left_on, str) else list(left_on)
                    tracker.record_read(tracker.key(df), cols)

                # Track columns read from right DataFrame
                if isinstance(right, pd.DataFrame):
                    if on is not None:
                        cols = [on] if isinstance(on, str) else list(on)
                        tracker.record_read(tracker.key(right), cols)
                    if right_on is not None:
                        cols = [right_on] if isinstance(right_on, str) else list(right_on)
                        tracker.record_read(tracker.key(right), cols)

            return original_merge(df, right, how=how, on=on, left_on=left_on,
                                  right_on=right_on, left_index=left_index,
                                  right_index=right_index, sort=sort, suffixes=suffixes,
                                  copy=copy, indicator=indicator, validate=validate)

        pd.DataFrame.merge = tracked_merge

        # ========== DataFrameGroupBy.__getitem__ ==========
        try:
            from pandas.core.groupby import DataFrameGroupBy
            self._original_methods['DataFrameGroupBy.__getitem__'] = DataFrameGroupBy.__getitem__
            original_gb_getitem = self._original_methods['DataFrameGroupBy.__getitem__']

            def tracked_gb_getitem(gb, key):
                tracker = ColumnAccessTracker._get_active_tracker()

                # Import cudf_compat for proxy detection
                from flowbook.kernel_support import cudf_compat

                # Check for cudf GroupBy/proxy FIRST to avoid recursion
                # The cudf.pandas proxy system causes infinite recursion when our
                # patched method calls original_gb_getitem on a proxy object
                if cudf_compat.is_cudf_groupby(gb) or cudf_compat.is_cudf_proxy(gb):
                    # Still track column access using our stored mapping
                    if tracker is not None:
                        df_id = tracker._groupby_to_df.get(tracker.key(gb))
                        if df_id is not None:
                            str_keys = (
                                _column_label_strings_from_iterable(key)
                                if isinstance(key, list)
                                else _column_label_strings(key)
                            )
                            if str_keys:
                                tracker.record_read(df_id, str_keys)
                    # Call cudf's native method directly (bypass proxy recursion)
                    return cudf_compat.call_native_groupby_getitem(gb, key)

                # Standard pandas handling below
                if tracker is not None:
                    df_id = None
                    try:
                        df = gb.obj
                        if isinstance(df, pd.DataFrame):
                            df_id = tracker.key(df)
                    except AttributeError:
                        # Fallback: look up DataFrame id from groupby mapping
                        df_id = tracker._groupby_to_df.get(tracker.key(gb))

                    if df_id is not None:
                        str_keys = (
                            _column_label_strings_from_iterable(key)
                            if isinstance(key, list)
                            else _column_label_strings(key)
                        )
                        if str_keys:
                            tracker.record_read(df_id, str_keys)
                return original_gb_getitem(gb, key)

            DataFrameGroupBy.__getitem__ = tracked_gb_getitem
        except (ImportError, AttributeError):
            pass

        # ========== DataFrame.sort_values ==========
        self._original_methods['DataFrame.sort_values'] = pd.DataFrame.sort_values
        original_sort_values = self._original_methods['DataFrame.sort_values']

        def tracked_sort_values(df: pd.DataFrame, by, **kwargs):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None:
                cols = [by] if isinstance(by, str) else list(by)
                tracker.record_read(tracker.key(df), cols)
            return original_sort_values(df, by, **kwargs)

        pd.DataFrame.sort_values = tracked_sort_values

        # ========== DataFrame.drop_duplicates ==========
        self._original_methods['DataFrame.drop_duplicates'] = pd.DataFrame.drop_duplicates
        original_drop_duplicates = self._original_methods['DataFrame.drop_duplicates']

        def tracked_drop_duplicates(df: pd.DataFrame, subset=None, **kwargs):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None and subset is not None:
                cols = [subset] if isinstance(subset, str) else list(subset)
                tracker.record_read(tracker.key(df), cols)
            return original_drop_duplicates(df, subset=subset, **kwargs)

        pd.DataFrame.drop_duplicates = tracked_drop_duplicates

        # ========== DataFrame aggregation/transformation methods ==========
        # These methods read all (or all numeric) columns. We record reads of
        # every column so that column-level staleness works correctly.
        # Without this, df.sum() would only produce Var(df) in the read set,
        # and Col writes wouldn't trigger staleness (Col ▷ Var = false).
        for method_name in ALL_COL_READ_METHODS:
            original = getattr(pd.DataFrame, method_name, None)
            if original is None:
                continue
            self._original_methods[f'DataFrame.{method_name}'] = original

            def _make_all_col_tracked(orig, name):
                def tracked_method(df_self, *args, **kwargs):
                    tracker = ColumnAccessTracker._get_active_tracker()
                    if tracker is not None:
                        if name == 'apply' and _apply_is_by_row(args, kwargs):
                            cols = _row_function_columns(args, kwargs, df_self)
                            if cols is not None:
                                df_id = tracker.key(df_self)
                                if tracker.is_tracked(df_id):
                                    tracker.record_read(df_id, cols)
                                with _reads_suppressed(tracker, df_self):
                                    return orig(df_self, *args, **kwargs)
                        tracker.record_whole_read(df_self)
                    return orig(df_self, *args, **kwargs)
                tracked_method.__name__ = name
                tracked_method.__doc__ = orig.__doc__
                return tracked_method

            setattr(pd.DataFrame, method_name, _make_all_col_tracked(original, method_name))

        # ========== DataFrame.values (property) ==========
        original_values_fget = pd.DataFrame.values.fget
        if original_values_fget is not None:
            self._original_methods['DataFrame.values'] = original_values_fget

            def tracked_values(df_self):
                tracker = ColumnAccessTracker._get_active_tracker()
                if tracker is not None:
                    tracker.record_whole_read(df_self)
                return original_values_fget(df_self)

            pd.DataFrame.values = property(tracked_values)

        # ========== pandas.concat (module-level function) ==========
        # pd.concat([df1, df2]) reads every column of each input frame.
        original_concat = pd.concat
        self._original_methods['pandas.concat'] = original_concat

        def tracked_concat(objs, *args, **kwargs):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None:
                if isinstance(objs, dict):
                    frames = list(objs.values())
                elif isinstance(objs, (list, tuple)):
                    frames = list(objs)
                elif isinstance(objs, (pd.DataFrame, pd.Series)):
                    frames = [objs]
                else:
                    # Generator/iterable: materialize so we can both inspect
                    # it and still hand a usable sequence to pandas.
                    try:
                        objs = list(objs)
                        frames = objs
                    except TypeError:
                        frames = []
                for obj in frames:
                    if isinstance(obj, pd.DataFrame):
                        tracker.record_whole_read(obj)
            return original_concat(objs, *args, **kwargs)

        tracked_concat.__doc__ = original_concat.__doc__
        pd.concat = tracked_concat

        # ========== DataFrame._set_axis (index/columns setter) ==========
        # pd.DataFrame.index is an AxisProperty (Cython descriptor), not a
        # Python property, so we can't patch fget/fset. Instead patch _set_axis,
        # which is called when df.index = ... (axis=0) or df.columns = ... (axis=1).
        self._original_methods['DataFrame._set_axis'] = pd.DataFrame._set_axis
        original_set_axis = self._original_methods['DataFrame._set_axis']

        # ``axis`` is the BlockManager axis: a DataFrame's columns are
        # manager axis 0 and its index is manager axis 1 (AxisProperty).
        # The original patch treated axis 0 as the index, so ``df.index = ...``
        # went unrecorded and ``df.columns = ...`` became a Rows write.
        def patched_set_axis(df_self, axis, labels):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is None or tracker._cell_id is None:
                return original_set_axis(df_self, axis, labels)
            if axis == 1:
                from flowbook.kernel_support.column_provenance import DataFrameProvenanceTracker
                DataFrameProvenanceTracker.record_index_mutation(df_self, tracker._cell_id)
                tracker.record_index_mutation(tracker.key(df_self))
                return original_set_axis(df_self, axis, labels)
            with suspend_column_tracking():
                pre_cols = [str(c) for c in df_self.columns]
            result = original_set_axis(df_self, axis, labels)
            with suspend_column_tracking():
                post_cols = [str(c) for c in df_self.columns]
            if post_cols != pre_cols:
                df_id = tracker.key(df_self)
                tracker.record_cols_write(df_id)
                for col in set(pre_cols) - set(post_cols):
                    tracker.record_column_deletion(df_id, col)
                added = [c for c in post_cols if c not in set(pre_cols)]
                if added:
                    tracker.record_write(df_id, added)
            return result

        pd.DataFrame._set_axis = patched_set_axis

        # ========== Inplace method provenance wrapper ==========
        # Wraps DataFrame methods that accept inplace=True to detect
        # row mutations, index mutations, and dtype changes.
        import functools

        def _wrap_inplace_for_provenance(original, method_name):
            @functools.wraps(original)
            def wrapper(df_self, *args, inplace=False, **kwargs):
                tracker = ColumnAccessTracker._get_active_tracker()
                if not inplace or tracker is None or tracker._cell_id is None:
                    return original(df_self, *args, inplace=inplace, **kwargs)

                # Snapshot under suspension: len()/.index/.dtypes go through
                # patched accessors and would otherwise record spurious
                # structural/column READS of the mutated frame, turning every
                # inplace call into a false read-and-write conflict.
                from flowbook.kernel_support.structural_tracking import (
                    suspend_structural_tracking,
                )

                with suspend_column_tracking(), suspend_structural_tracking():
                    pre_len = len(df_self)
                    pre_index = df_self.index.copy()
                    pre_dtypes = {str(c): t for c, t in df_self.dtypes.items()}
                    pre_cols = [str(c) for c in df_self.columns]

                result = original(df_self, *args, inplace=True, **kwargs)

                with suspend_column_tracking(), suspend_structural_tracking():
                    len_changed = len(df_self) != pre_len
                    index_changed = not df_self.index.equals(pre_index)
                    post_dtypes = {str(c): t for c, t in df_self.dtypes.items()}
                    post_cols = [str(c) for c in df_self.columns]

                # Record OUTSIDE the suspension blocks — the record_* methods
                # are no-ops while suspended.
                from flowbook.kernel_support.column_provenance import DataFrameProvenanceTracker
                cell_id = tracker._cell_id
                df_id = tracker.key(df_self)
                if len_changed:
                    DataFrameProvenanceTracker.record_row_mutation(df_self, cell_id)
                    tracker.record_row_mutation(df_id)
                if index_changed:
                    DataFrameProvenanceTracker.record_index_mutation(df_self, cell_id)
                    tracker.record_index_mutation(df_id)
                for col in post_dtypes:
                    if col in pre_dtypes and pre_dtypes[col] != post_dtypes[col]:
                        DataFrameProvenanceTracker.record_dtype_change(df_self, col, cell_id)
                        tracker.record_dtype_change(df_id, col)
                if post_cols != pre_cols:
                    # The column set changed (rename(columns=..., inplace=True)):
                    # Cols(d), plus the labels that disappeared or appeared (CR-3)
                    tracker.record_cols_write(df_id)
                    for col in set(pre_cols) - set(post_cols):
                        tracker.record_column_deletion(df_id, col)
                    added = [c for c in post_cols if c not in set(pre_cols)]
                    if added:
                        tracker.record_write(df_id, added)

                return result
            return wrapper

        _INPLACE_METHODS = [
            'dropna', 'drop_duplicates', 'reset_index', 'set_index',
            'sort_index', 'sort_values', 'rename', 'fillna', 'replace',
        ]

        for method_name in _INPLACE_METHODS:
            original = getattr(pd.DataFrame, method_name, None)
            if original is None:
                continue
            key = f'DataFrame.{method_name}_provenance'
            # Only save original if not already saved by an earlier patch
            if f'DataFrame.{method_name}' not in self._original_methods:
                self._original_methods[f'DataFrame.{method_name}'] = original
            self._original_methods[key] = original
            wrapped = _wrap_inplace_for_provenance(
                self._original_methods[f'DataFrame.{method_name}'], method_name
            )
            setattr(pd.DataFrame, method_name, wrapped)

        # ========== NDFrame.__finalize__ (derived frames, T1) ==========
        # pandas calls result.__finalize__(source) on nearly every result it
        # computes from a frame (selection, mask, copy, groupby aggregate,
        # sort, head, arithmetic, ...; merge/concat pass the operation, whose
        # .left/.right/.objs are the inputs). Recording result -> sources lets
        # a later read of the result count as a read of the source frame.
        self._original_methods['NDFrame.__finalize__'] = NDFrame.__finalize__
        original_finalize = NDFrame.__finalize__

        def tracked_finalize(obj, other, method=None, **kwargs):
            result = original_finalize(obj, other, method=method, **kwargs)
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is not None and not ColumnAccessTracker._suspended and isinstance(obj, pd.DataFrame):
                if isinstance(other, pd.DataFrame):
                    sources = [other]
                elif hasattr(other, "objs"):
                    sources = list(getattr(other, "objs") or [])
                elif hasattr(other, "left") and hasattr(other, "right"):
                    sources = [other.left, other.right]
                else:
                    sources = []
                if sources:
                    tracker.record_derivation(obj, sources)
                    # gb[[cols]].mean(): pandas names the whole grouped frame as
                    # the source, but the list fixes the result's columns
                    if method == "groupby":
                        gb = sys._getframe(1).f_locals.get("self")
                        if isinstance(getattr(gb, "_selection", None), (list, tuple, pd.Index, np.ndarray)):
                            tracker.record_columns_chosen(obj)
            return result

        NDFrame.__finalize__ = tracked_finalize

        # ========== DataFrame.eval / DataFrame.query (T3) ==========
        # Record the names the expression uses, not every column; pandas'
        # resolvers touch every column internally.
        for method_name in _EXPRESSION_METHODS:
            original = getattr(pd.DataFrame, method_name, None)
            if original is None:
                continue
            self._original_methods[f'DataFrame.{method_name}'] = original

            def _make_expr_tracked(orig, name):
                def tracked_expr(df_self, expr, *args, **kwargs):
                    tracker = ColumnAccessTracker._get_active_tracker()
                    if tracker is None:
                        return orig(df_self, expr, *args, **kwargs)
                    reads, _targets = _expression_names(expr)
                    labels = {str(c) for c in df_self.columns}
                    df_id = tracker.key(df_self)
                    if tracker.is_tracked(df_id):
                        tracker.record_read(df_id, sorted(reads & labels))
                    with _reads_suppressed(tracker, df_self):
                        return orig(df_self, expr, *args, **kwargs)
                tracked_expr.__name__ = name
                tracked_expr.__doc__ = orig.__doc__
                return tracked_expr

            setattr(pd.DataFrame, method_name, _make_expr_tracked(original, method_name))

        # ========== DataFrame.__setattr__ (T3) ==========
        # `df.a = v` on an existing column a: pandas looks df.a up (getattr ->
        # df['a']) only to choose the branch, then does df['a'] = v. Done here
        # directly, so the lookup is recorded as a membership probe, not a read
        # of a's values: NoReadAndWrite ignores it if a is still a column when
        # the cell ends (a rerun takes the same branch). Any other attribute
        # assignment records no column reads.
        self._original_methods['DataFrame.__setattr__'] = pd.DataFrame.__setattr__
        original_setattr = pd.DataFrame.__setattr__

        def tracked_setattr(df_self, name, value):
            tracker = ColumnAccessTracker._get_active_tracker()
            if tracker is None or name.startswith('_'):
                return original_setattr(df_self, name, value)
            from flowbook.kernel_support.structural_tracking import suspend_structural_tracking
            if _setattr_assigns_column(df_self, name):
                tracker.record_membership_probe(df_self, name)
                with suspend_structural_tracking():
                    df_self[name] = value
                return None
            with _reads_suppressed(tracker, df_self), suspend_structural_tracking():
                return original_setattr(df_self, name, value)

        pd.DataFrame.__setattr__ = tracked_setattr

        # ========== .at / .iat setitem (AUDIT-4) ==========
        # A single-cell update keeps the other rows: read and write of the column.
        try:
            from pandas.core.indexing import _AtIndexer, _iAtIndexer
            for cls, cname in ((_AtIndexer, '_AtIndexer'), (_iAtIndexer, '_iAtIndexer')):
                self._original_methods[f'{cname}.__setitem__'] = cls.__setitem__

                def _make_at_setitem(orig, positional):
                    def tracked_at_setitem(indexer, key, value):
                        tracker = ColumnAccessTracker._get_active_tracker()
                        if tracker is not None:
                            df = indexer.obj
                            if isinstance(df, pd.DataFrame) and isinstance(key, tuple) and len(key) == 2:
                                col = key[1]
                                if positional:
                                    try:
                                        col = df.columns[col]
                                    except Exception:
                                        col = None
                                if col is not None:
                                    k = tracker.key(df)
                                    tracker.record_update_read(df, [str(col)])
                                    tracker.record_write(k, [str(col)])
                            del df
                        return orig(indexer, key, value)
                    return tracked_at_setitem

                cls.__setitem__ = _make_at_setitem(cls.__setitem__, cname == '_iAtIndexer')
                self._original_methods[f'{cname}.__getitem__'] = cls.__getitem__

                def _make_at_getitem(orig, positional):
                    def tracked_at_getitem(indexer, key):
                        _record_indexer_getitem(indexer, key, positional)
                        return orig(indexer, key)
                    return tracked_at_getitem

                cls.__getitem__ = _make_at_getitem(cls.__getitem__, cname == '_iAtIndexer')
        except (ImportError, AttributeError):
            pass

        # Save to class-level storage for other instances
        ColumnAccessTracker._class_original_methods = self._original_methods.copy()

    def _restore_dataframe_methods(self) -> None:
        """Restore original DataFrame methods."""
        # Restore DataFrame methods
        if 'DataFrame.__getitem__' in self._original_methods:
            pd.DataFrame.__getitem__ = self._original_methods['DataFrame.__getitem__']
        if 'DataFrame.__setitem__' in self._original_methods:
            pd.DataFrame.__setitem__ = self._original_methods['DataFrame.__setitem__']
        if 'DataFrame.assign' in self._original_methods:
            pd.DataFrame.assign = self._original_methods['DataFrame.assign']
        if 'DataFrame.drop' in self._original_methods:
            pd.DataFrame.drop = self._original_methods['DataFrame.drop']
        if 'DataFrame.groupby' in self._original_methods:
            pd.DataFrame.groupby = self._original_methods['DataFrame.groupby']
        if 'DataFrame.merge' in self._original_methods:
            pd.DataFrame.merge = self._original_methods['DataFrame.merge']
        if 'DataFrame.sort_values' in self._original_methods:
            pd.DataFrame.sort_values = self._original_methods['DataFrame.sort_values']
        if 'DataFrame.drop_duplicates' in self._original_methods:
            pd.DataFrame.drop_duplicates = self._original_methods['DataFrame.drop_duplicates']

        # Restore aggregation/transformation/operator methods
        for method_name in ALL_COL_READ_METHODS:
            key = f'DataFrame.{method_name}'
            if key in self._original_methods:
                setattr(pd.DataFrame, method_name, self._original_methods[key])

        # Restore pandas.concat
        if 'pandas.concat' in self._original_methods:
            pd.concat = self._original_methods['pandas.concat']

        # Restore values property
        if 'DataFrame.values' in self._original_methods:
            pd.DataFrame.values = property(self._original_methods['DataFrame.values'])

        # Restore _set_axis
        if 'DataFrame._set_axis' in self._original_methods:
            pd.DataFrame._set_axis = self._original_methods['DataFrame._set_axis']

        # Restore __finalize__, eval/query, __setattr__, at/iat
        if 'NDFrame.__finalize__' in self._original_methods:
            NDFrame.__finalize__ = self._original_methods['NDFrame.__finalize__']
        for method_name in _EXPRESSION_METHODS:
            key = f'DataFrame.{method_name}'
            if key in self._original_methods:
                setattr(pd.DataFrame, method_name, self._original_methods[key])
        if 'DataFrame.__setattr__' in self._original_methods:
            pd.DataFrame.__setattr__ = self._original_methods['DataFrame.__setattr__']
        try:
            from pandas.core.indexing import _AtIndexer, _iAtIndexer
            for cls, cname in ((_AtIndexer, '_AtIndexer'), (_iAtIndexer, '_iAtIndexer')):
                if f'{cname}.__getitem__' in self._original_methods:
                    cls.__getitem__ = self._original_methods[f'{cname}.__getitem__']
            if '_AtIndexer.__setitem__' in self._original_methods:
                _AtIndexer.__setitem__ = self._original_methods['_AtIndexer.__setitem__']
            if '_iAtIndexer.__setitem__' in self._original_methods:
                _iAtIndexer.__setitem__ = self._original_methods['_iAtIndexer.__setitem__']
        except (ImportError, AttributeError):
            pass

        # Restore inplace methods
        for method_name in ['dropna', 'drop_duplicates', 'reset_index', 'set_index',
                            'sort_index', 'sort_values', 'rename', 'fillna', 'replace']:
            key = f'DataFrame.{method_name}'
            if key in self._original_methods:
                setattr(pd.DataFrame, method_name, self._original_methods[key])

        # Restore indexer methods
        try:
            from pandas.core.indexing import _LocIndexer, _iLocIndexer
            if '_LocIndexer.__getitem__' in self._original_methods:
                _LocIndexer.__getitem__ = self._original_methods['_LocIndexer.__getitem__']
            if '_LocIndexer.__setitem__' in self._original_methods:
                _LocIndexer.__setitem__ = self._original_methods['_LocIndexer.__setitem__']
            if '_iLocIndexer.__getitem__' in self._original_methods:
                _iLocIndexer.__getitem__ = self._original_methods['_iLocIndexer.__getitem__']
            if '_iLocIndexer.__setitem__' in self._original_methods:
                _iLocIndexer.__setitem__ = self._original_methods['_iLocIndexer.__setitem__']
        except (ImportError, AttributeError):
            pass

        # Restore DataFrameGroupBy methods
        try:
            from pandas.core.groupby import DataFrameGroupBy
            if 'DataFrameGroupBy.__getitem__' in self._original_methods:
                DataFrameGroupBy.__getitem__ = self._original_methods['DataFrameGroupBy.__getitem__']
        except (ImportError, AttributeError):
            pass

        self._original_methods.clear()


def _indexer_reads(key, df: pd.DataFrame, positional: bool):
    """What ``df.loc[key]`` (or ``iloc`` if ``positional``) depends on.

    Returns (columns, column_set): the labels read, and whether the result also
    depends on which columns ``df`` has. Only explicit labels do not: positions,
    slices, masks, callables and row-only keys select other columns, or other
    values, when the column set changes.
    """
    everything = [str(c) for c in df.columns]
    if not isinstance(key, tuple) or len(key) != 2:
        return everything, True
    column_key = key[1]
    if positional:
        return [str(c) for c in _extract_columns_from_iloc_key(key, df)] or everything, True
    if isinstance(column_key, slice):
        try:
            return [str(c) for c in df.columns[df.columns.slice_indexer(
                column_key.start, column_key.stop, column_key.step)]], True
        except (KeyError, TypeError, ValueError):
            return everything, True
    if _names_columns(column_key, df):
        return _column_label_strings_from_iterable(column_key), False
    try:
        if not callable(column_key) and column_key in df.columns:
            return _column_label_strings(column_key), False
    except TypeError:
        pass
    return everything, True


def _called_by_pandas() -> bool:
    """Does the tracked access come from pandas' own code rather than the user's?"""
    frame = sys._getframe(1)
    while frame is not None:
        module = frame.f_globals.get('__name__') or ''
        if not module.startswith('flowbook.kernel_support.'):
            return module.startswith('pandas.')
        frame = frame.f_back
    return False


def _assigned_labels(key) -> Optional[list]:
    """Column labels named by the key of ``df.loc[key] = v``, or None if it
    selects columns another way (slice, mask, callable, rows only). The labels
    need not exist yet: the assignment creates them."""
    if not isinstance(key, tuple) or len(key) != 2:
        return None
    columns = key[1]
    if isinstance(columns, (list, pd.Index, np.ndarray)):
        labels = [_column_label_strings(c) for c in columns]
        return [c for label in labels for c in label] if all(labels) else None
    if isinstance(columns, slice) or callable(columns):
        return None
    return _column_label_strings(columns) or None


def _record_indexer_getitem(indexer, key, positional: bool) -> None:
    tracker = ColumnAccessTracker._get_active_tracker()
    df = indexer.obj
    if tracker is None or not isinstance(df, pd.DataFrame):
        return
    columns, column_set = _indexer_reads(key, df, positional)
    tracker.record_read(tracker.key(df), columns)
    # pandas also goes by position to columns it has already chosen (groupby agg);
    # the method that does so is what reads the column set, or not
    if column_set and not _called_by_pandas():
        tracker.record_cols_read(df)


def _extract_columns_from_loc_key(key, df: pd.DataFrame) -> list:
    """Extract column names from a .loc key."""
    if not isinstance(key, tuple):
        # Single key - could be row selector only
        return []

    if len(key) < 2:
        return []

    col_key = key[1]

    if isinstance(col_key, (list, pd.Index)):
        return _column_label_strings_from_iterable(col_key)
    elif not isinstance(col_key, slice) and _column_label_strings(col_key):
        return _column_label_strings(col_key)
    elif isinstance(col_key, slice):
        # Slice of columns - need to resolve against DataFrame columns
        try:
            cols = df.columns[col_key]
            return list(cols)
        except Exception:
            return []

    return []


def _extract_columns_from_iloc_key(key, df: pd.DataFrame) -> list:
    """Extract column names from a .iloc key (positional)."""
    if not isinstance(key, tuple):
        return []

    if len(key) < 2:
        return []

    col_key = key[1]
    columns = df.columns

    try:
        if isinstance(col_key, int):
            return [columns[col_key]]
        elif isinstance(col_key, list):
            return [columns[i] for i in col_key if isinstance(i, int)]
        elif isinstance(col_key, slice):
            return list(columns[col_key])
    except (IndexError, KeyError):
        pass

    return []


from contextlib import contextmanager


@contextmanager
def suspend_column_tracking():
    """Context manager to temporarily suspend column access tracking.

    Use this when code needs to access DataFrame columns without triggering
    tracking, such as during deepcopy operations for checkpoints.

    Example:
        with suspend_column_tracking():
            df_copy = df.copy()
            for col in df.columns:
                # Access columns without recording reads
                data = df[col]
    """
    was_suspended = ColumnAccessTracker._suspended
    ColumnAccessTracker._suspended = True
    try:
        yield
    finally:
        ColumnAccessTracker._suspended = was_suspended


def walk_dataframes(
    namespace: dict,
    prefix: str = "",
    visited: Optional[Set[int]] = None
) -> Generator[Tuple[str, pd.DataFrame], None, None]:
    """
    Recursively find all DataFrames in namespace, including nested in objects.

    Handles:
    - Top-level variables: df
    - Dict values: data['train']
    - List/tuple items: datasets[0]
    - Object attributes: obj.df

    Args:
        namespace: The namespace dict to walk
        prefix: Current path prefix for nested access
        visited: Set of visited object IDs to prevent cycles

    Yields:
        Tuples of (path, DataFrame) for each DataFrame found
    """
    # Local import to avoid circular dependency
    from flowbook.kernel_support.checkpoint import is_valid_variable_name

    if visited is None:
        visited = set()

    for key, val in namespace.items():
        # Skip IPython special variables and private variables
        if not isinstance(key, str) or not is_valid_variable_name(key):
            continue

        # Avoid cycles
        val_id = id(val)
        if val_id in visited:
            continue
        visited.add(val_id)

        # Build path
        if prefix:
            path = f"{prefix}['{key}']"
        else:
            path = str(key)

        # Skip modules - they can have DataFrames but we don't want to walk into them
        if isinstance(val, types.ModuleType):
            continue

        if _is_dataframe(val):
            yield path, val
        elif isinstance(val, dict):
            yield from walk_dataframes(val, path, visited)
        elif isinstance(val, (list, tuple)):
            # OPTIMIZATION: Skip large lists/tuples that contain only primitives
            # They cannot contain DataFrames, so no point iterating through them
            if len(val) >= _LARGE_CONTAINER_THRESHOLD:
                if isinstance(val, list) and _is_primitive_list(val):
                    continue
                if isinstance(val, tuple) and _is_primitive_tuple(val):
                    continue
            for i, item in enumerate(val):
                item_id = id(item)
                if item_id in visited:
                    continue
                visited.add(item_id)
                # Skip modules in lists/tuples
                if isinstance(item, types.ModuleType):
                    continue
                item_path = f"{path}[{i}]"
                if _is_dataframe(item):
                    yield item_path, item
                elif isinstance(item, dict):
                    yield from walk_dataframes(item, item_path, visited)
                elif hasattr(item, '__dict__') and not callable(item):
                    yield from _walk_object_attrs(item, item_path, visited)
        elif hasattr(val, '__dict__') and not callable(val):
            # Recurse into object attributes
            yield from _walk_object_attrs(val, path, visited)


def _walk_object_attrs(
    obj: Any,
    prefix: str,
    visited: Set[int]
) -> Generator[Tuple[str, pd.DataFrame], None, None]:
    """
    Walk object attributes looking for DataFrames.

    Args:
        obj: The object to inspect
        prefix: Current path prefix
        visited: Set of visited object IDs

    Yields:
        Tuples of (path, DataFrame) for each DataFrame found
    """
    try:
        attrs = vars(obj)  # Get instance __dict__
    except TypeError:
        return  # Can't get vars for this object

    # Make a copy of items to avoid "dictionary changed size during iteration" errors
    for attr_name, attr_val in list(attrs.items()):
        # Skip private attributes
        if attr_name.startswith('_'):
            continue

        val_id = id(attr_val)
        if val_id in visited:
            continue
        visited.add(val_id)

        # Skip modules
        if isinstance(attr_val, types.ModuleType):
            continue

        path = f"{prefix}.{attr_name}"

        if _is_dataframe(attr_val):
            yield path, attr_val
        elif isinstance(attr_val, dict):
            yield from walk_dataframes(attr_val, path, visited)
        elif isinstance(attr_val, (list, tuple)):
            # OPTIMIZATION: Skip large lists/tuples that contain only primitives
            if len(attr_val) >= _LARGE_CONTAINER_THRESHOLD:
                if isinstance(attr_val, list) and _is_primitive_list(attr_val):
                    continue
                if isinstance(attr_val, tuple) and _is_primitive_tuple(attr_val):
                    continue
            for i, item in enumerate(attr_val):
                item_id = id(item)
                if item_id in visited:
                    continue
                visited.add(item_id)
                # Skip modules in lists/tuples
                if isinstance(item, types.ModuleType):
                    continue
                item_path = f"{path}[{i}]"
                if _is_dataframe(item):
                    yield item_path, item
                elif hasattr(item, '__dict__') and not callable(item):
                    yield from _walk_object_attrs(item, item_path, visited)
        elif hasattr(attr_val, '__dict__') and not callable(attr_val):
            yield from _walk_object_attrs(attr_val, path, visited)


def walk_pandas_objects(
    namespace: dict,
    prefix: str = "",
    visited: Optional[Set[int]] = None
) -> Generator[Tuple[str, Any], None, None]:
    """
    Recursively find all DataFrames AND Series in namespace, including nested in objects.

    This is similar to walk_dataframes but also yields Series objects, which is
    needed for structural tracking (Series have index, dtype, name, etc.).

    Handles:
    - Top-level variables: df, s
    - Dict values: data['train']
    - List/tuple items: datasets[0]
    - Object attributes: obj.df

    Args:
        namespace: The namespace dict to walk
        prefix: Current path prefix for nested access
        visited: Set of visited object IDs to prevent cycles

    Yields:
        Tuples of (path, pandas_object) for each DataFrame or Series found
    """
    # Local import to avoid circular dependency
    from flowbook.kernel_support.checkpoint import is_valid_variable_name

    if visited is None:
        visited = set()

    for key, val in namespace.items():
        # Skip IPython special variables and private variables
        if not isinstance(key, str) or not is_valid_variable_name(key):
            continue

        # Avoid cycles
        val_id = id(val)
        if val_id in visited:
            continue
        visited.add(val_id)

        # Build path
        if prefix:
            path = f"{prefix}['{key}']"
        else:
            path = str(key)

        # Skip modules - they can have DataFrames but we don't want to walk into them
        if isinstance(val, types.ModuleType):
            continue

        if _is_dataframe(val):
            yield path, val
        elif _is_series(val):
            yield path, val
        elif isinstance(val, dict):
            yield from walk_pandas_objects(val, path, visited)
        elif isinstance(val, (list, tuple)):
            # OPTIMIZATION: Skip large lists/tuples that contain only primitives
            # They cannot contain DataFrames/Series, so no point iterating through them
            if len(val) >= _LARGE_CONTAINER_THRESHOLD:
                if isinstance(val, list) and _is_primitive_list(val):
                    continue
                if isinstance(val, tuple) and _is_primitive_tuple(val):
                    continue
            for i, item in enumerate(val):
                item_id = id(item)
                if item_id in visited:
                    continue
                visited.add(item_id)
                # Skip modules in lists/tuples
                if isinstance(item, types.ModuleType):
                    continue
                item_path = f"{path}[{i}]"
                if _is_dataframe(item):
                    yield item_path, item
                elif _is_series(item):
                    yield item_path, item
                elif isinstance(item, dict):
                    yield from walk_pandas_objects(item, item_path, visited)
                elif hasattr(item, '__dict__') and not callable(item):
                    yield from _walk_object_attrs_pandas(item, item_path, visited)
        elif hasattr(val, '__dict__') and not callable(val):
            # Recurse into object attributes
            yield from _walk_object_attrs_pandas(val, path, visited)


def _walk_object_attrs_pandas(
    obj: Any,
    prefix: str,
    visited: Set[int]
) -> Generator[Tuple[str, Any], None, None]:
    """
    Walk object attributes looking for DataFrames and Series.

    Args:
        obj: The object to inspect
        prefix: Current path prefix
        visited: Set of visited object IDs

    Yields:
        Tuples of (path, pandas_object) for each DataFrame or Series found
    """
    try:
        attrs = vars(obj)  # Get instance __dict__
    except TypeError:
        return  # Can't get vars for this object

    # Make a copy of items to avoid "dictionary changed size during iteration" errors
    for attr_name, attr_val in list(attrs.items()):
        # Skip private attributes
        if attr_name.startswith('_'):
            continue

        val_id = id(attr_val)
        if val_id in visited:
            continue
        visited.add(val_id)

        # Skip modules
        if isinstance(attr_val, types.ModuleType):
            continue

        path = f"{prefix}.{attr_name}"

        if _is_dataframe(attr_val):
            yield path, attr_val
        elif _is_series(attr_val):
            yield path, attr_val
        elif isinstance(attr_val, dict):
            yield from walk_pandas_objects(attr_val, path, visited)
        elif isinstance(attr_val, (list, tuple)):
            # OPTIMIZATION: Skip large lists/tuples that contain only primitives
            if len(attr_val) >= _LARGE_CONTAINER_THRESHOLD:
                if isinstance(attr_val, list) and _is_primitive_list(attr_val):
                    continue
                if isinstance(attr_val, tuple) and _is_primitive_tuple(attr_val):
                    continue
            for i, item in enumerate(attr_val):
                item_id = id(item)
                if item_id in visited:
                    continue
                visited.add(item_id)
                # Skip modules in lists/tuples
                if isinstance(item, types.ModuleType):
                    continue
                item_path = f"{path}[{i}]"
                if _is_dataframe(item):
                    yield item_path, item
                elif _is_series(item):
                    yield item_path, item
                elif hasattr(item, '__dict__') and not callable(item):
                    yield from _walk_object_attrs_pandas(item, item_path, visited)
        elif hasattr(attr_val, '__dict__') and not callable(attr_val):
            yield from _walk_object_attrs_pandas(attr_val, path, visited)
