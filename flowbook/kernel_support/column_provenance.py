"""
DataFrame Provenance Tracking via a side table.

Records which cell first caused each structural change to a DataFrame by
storing a single DataFrameProvenance object in a module-level side table
keyed by the frame's identity (weakly referenced, so it never keeps a frame
alive). It used to live in ``df.attrs``, which leaked into user-visible state:
``df.attrs`` listings, ``to_parquet`` (not JSON-serializable) and ``attrs``
propagation into derived frames (AUDIT-19).

This enables the enforcer to recover the correct WriteLoc types on
re-execution, where checkpoint diffs may miss idempotent structural changes
(e.g. ColumnAdded degrades to ColumnModified, RowsAdded vanishes entirely).

Tracked structural effects:
    - Column addition:  col_origins   {col: cell_id}  — first writer wins
    - Column deletion:  col_deletions {col: cell_id}  — first deleter wins
    - Dtype change:     dtype_origins {col: cell_id}  — first changer wins
    - Row mutation:     row_mutators  set of cell_ids
    - Index mutation:   index_mutators set of cell_ids

Design:
    - First writer/deleter/changer wins: provenance records the original
      creator so re-execution doesn't overwrite.
    - record_var_write resets ALL provenance (DataFrame was replaced/created).
    - Provenance is attached to the object identity: it survives aliasing but
      not copies (copies, including checkpoint restores, start without it).
      No production code reads it back today; it is diagnostic state.
    - cudf.pandas proxy DataFrames keep it in a private attribute on the proxy
      (see _provenance_store), which does not travel to copies either.
"""

import copy as copy_module
import weakref
from typing import Dict, Optional, Set

import pandas as pd

from flowbook.kernel_support import cudf_compat

PROVENANCE_KEY = '_flowbook_provenance'

# Attribute holding the provenance dict on a cudf.pandas proxy DataFrame.
_PROXY_STORE_ATTR = '_flowbook_provenance_store'


# id(df) -> (weakref to df, store dict). The weakref callback drops the entry
# when the frame is collected, so a reused id never sees a stale store.
_SIDE_TABLE: Dict[int, tuple] = {}


def _side_store(df) -> dict:
    key = id(df)
    entry = _SIDE_TABLE.get(key)
    if entry is not None and entry[0]() is df:
        return entry[1]
    store: dict = {}
    try:
        ref = weakref.ref(df, lambda _r, k=key: _SIDE_TABLE.pop(k, None))
    except TypeError:
        return store  # not weak-referenceable: provenance is not kept
    _SIDE_TABLE[key] = (ref, store)
    return store


def _provenance_store(df) -> dict:
    """The dict that holds a DataFrame's provenance.

    For a pandas DataFrame this is an entry in the module side table (never
    ``df.attrs``: AUDIT-19). A cudf.pandas proxy DataFrame
    must not touch ``attrs``: cudf.DataFrame has none, so cudf.pandas converts
    a GPU-backed proxy to pandas to serve it and keeps it on the CPU from then
    on, and every later operation on the frame runs in pandas (it made the
    evaluation's RAPIDS notebooks several times slower). The proxy keeps the
    dict in a private attribute instead; cudf.pandas stores underscore
    attributes on the proxy itself without converting it.
    """
    if cudf_compat.is_cudf_proxy(df):
        store = df.__dict__.get(_PROXY_STORE_ATTR)
        if store is None:
            store = {}
            object.__setattr__(df, _PROXY_STORE_ATTR, store)
        return store
    return _side_store(df)


class DataFrameProvenance:
    """All structural provenance for a DataFrame.

    Stored as a single object under PROVENANCE_KEY in the frame's side-table store.
    """

    __slots__ = (
        'col_origins',
        'col_deletions',
        'dtype_origins',
        'row_mutators',
        'index_mutators',
    )

    def __init__(self):
        self.col_origins: Dict[str, str] = {}
        self.col_deletions: Dict[str, str] = {}
        self.dtype_origins: Dict[str, str] = {}
        self.row_mutators: Set[str] = set()
        self.index_mutators: Set[str] = set()

    def __copy__(self):
        new = DataFrameProvenance()
        new.col_origins = self.col_origins.copy()
        new.col_deletions = self.col_deletions.copy()
        new.dtype_origins = self.dtype_origins.copy()
        new.row_mutators = self.row_mutators.copy()
        new.index_mutators = self.index_mutators.copy()
        return new

    def __deepcopy__(self, memo):
        # All fields are flat (str keys/values), shallow copy of each suffices.
        return self.__copy__()


class DataFrameProvenanceTracker:
    """Static methods to read/write DataFrameProvenance on a DataFrame."""

    @staticmethod
    def _get_or_create(df: pd.DataFrame) -> DataFrameProvenance:
        """Get existing provenance or create a fresh one."""
        prov = _provenance_store(df).get(PROVENANCE_KEY)
        if prov is None:
            prov = DataFrameProvenance()
            _provenance_store(df)[PROVENANCE_KEY] = prov
        return prov

    # ── Recording methods ──────────────────────────────────────────────

    @staticmethod
    def record_var_write(df: pd.DataFrame, cell_id: str) -> None:
        """Record that a DataFrame was assigned to a variable.

        Resets ALL provenance. All existing columns are attributed to
        cell_id. This covers pd.read_csv(), pd.DataFrame(), df.merge(),
        pd.concat(), etc.
        """
        prov = DataFrameProvenance()
        prov.col_origins = {str(col): cell_id for col in df.columns}
        _provenance_store(df)[PROVENANCE_KEY] = prov

    @staticmethod
    def record_column_write(
        df: pd.DataFrame, col_name: str, cell_id: str
    ) -> None:
        """Record a column write. First writer wins — does not overwrite
        an existing origin."""
        prov = DataFrameProvenanceTracker._get_or_create(df)
        if col_name not in prov.col_origins:
            prov.col_origins[col_name] = cell_id

    @staticmethod
    def record_column_delete(
        df: pd.DataFrame, col_name: str, cell_id: Optional[str] = None
    ) -> None:
        """Remove column from origins and optionally record who deleted it.

        First deleter wins — does not overwrite an existing deletion record.
        """
        prov = DataFrameProvenanceTracker._get_or_create(df)
        prov.col_origins.pop(col_name, None)
        if cell_id is not None and col_name not in prov.col_deletions:
            prov.col_deletions[col_name] = cell_id

    @staticmethod
    def record_dtype_change(
        df: pd.DataFrame, col_name: str, cell_id: str
    ) -> None:
        """Record a dtype change. First changer wins per column."""
        prov = DataFrameProvenanceTracker._get_or_create(df)
        if col_name not in prov.dtype_origins:
            prov.dtype_origins[col_name] = cell_id

    @staticmethod
    def record_row_mutation(df: pd.DataFrame, cell_id: str) -> None:
        """Record that this cell mutated rows (add/remove)."""
        prov = DataFrameProvenanceTracker._get_or_create(df)
        prov.row_mutators.add(cell_id)

    @staticmethod
    def record_index_mutation(df: pd.DataFrame, cell_id: str) -> None:
        """Record that this cell mutated the index."""
        prov = DataFrameProvenanceTracker._get_or_create(df)
        prov.index_mutators.add(cell_id)

    # ── Query methods ──────────────────────────────────────────────────

    @staticmethod
    def get_provenance(df: pd.DataFrame) -> Optional[DataFrameProvenance]:
        """Get the provenance object, or None if not set."""
        return _provenance_store(df).get(PROVENANCE_KEY)

    @staticmethod
    def get_origins(df: pd.DataFrame) -> Dict[str, str]:
        """Read the column origins dict."""
        prov = _provenance_store(df).get(PROVENANCE_KEY)
        return prov.col_origins if prov is not None else {}

    @staticmethod
    def get_columns_from_cell(
        df: pd.DataFrame, cell_id: str
    ) -> Set[str]:
        """Return the set of columns whose origin is the given cell_id."""
        prov = _provenance_store(df).get(PROVENANCE_KEY)
        if prov is None:
            return set()
        return {col for col, cid in prov.col_origins.items() if cid == cell_id}

    @staticmethod
    def is_column_added_by(
        df: pd.DataFrame, col_name: str, cell_id: str
    ) -> bool:
        """Check if a column was first created by the given cell."""
        prov = _provenance_store(df).get(PROVENANCE_KEY)
        return prov is not None and prov.col_origins.get(col_name) == cell_id

    @staticmethod
    def is_column_deleted_by(
        df: pd.DataFrame, col_name: str, cell_id: str
    ) -> bool:
        """Check if a column was first deleted by the given cell."""
        prov = _provenance_store(df).get(PROVENANCE_KEY)
        return prov is not None and prov.col_deletions.get(col_name) == cell_id

    @staticmethod
    def is_dtype_changed_by(
        df: pd.DataFrame, col_name: str, cell_id: str
    ) -> bool:
        """Check if a column's dtype was first changed by the given cell."""
        prov = _provenance_store(df).get(PROVENANCE_KEY)
        return prov is not None and prov.dtype_origins.get(col_name) == cell_id

    @staticmethod
    def is_row_mutator(df: pd.DataFrame, cell_id: str) -> bool:
        """Check if the given cell mutated rows."""
        prov = _provenance_store(df).get(PROVENANCE_KEY)
        return prov is not None and cell_id in prov.row_mutators

    @staticmethod
    def is_index_mutator(df: pd.DataFrame, cell_id: str) -> bool:
        """Check if the given cell mutated the index."""
        prov = _provenance_store(df).get(PROVENANCE_KEY)
        return prov is not None and cell_id in prov.index_mutators
