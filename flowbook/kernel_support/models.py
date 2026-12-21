"""
Pydantic models for kernel execution data structures.

This module defines type-safe models for data that flows through the kernel
during cell execution, including:

- TrackingData: Variable access patterns (reads, writes, column-level tracking)
- ExecutionProfile: Timing and profiling information
- ExecutionContext: Pre-execution state and configuration

These models ensure type safety and provide automatic serialization/deserialization
for communication between kernel components and the frontend.
"""

import os
from typing import Any, Dict, List, Optional, Set, Union
from pydantic import BaseModel, ConfigDict, Field

class TrackingData(BaseModel):
    """
    Captured variable access patterns during cell execution.

    This model represents the dynamic dependency information collected
    by TrackingDict during code execution. It tracks both variable-level
    and column-level (for DataFrames) access patterns.

    Attributes:
        reads_before_writes: Variables read before being written in the cell
        writes: All variables written during cell execution
        column_reads_before_writes: DataFrame columns read before written, by variable path
        column_writes: DataFrame columns written, by variable path
        structural_reads: Structural attributes/methods accessed per variable path

    Example:
        >>> data = TrackingData(
        ...     reads_before_writes=["df", "config"],
        ...     writes=["result", "df"],
        ...     column_reads_before_writes={"df": ["price", "quantity"]},
        ...     column_writes={"df": ["total"]},
        ...     structural_reads={"df": {"columns", "shape"}}
        ... )
    """

    reads_before_writes: Set[str] = Field(
        default_factory=set,
        description="Variables read before being written in this cell",
    )
    writes: Set[str] = Field(
        default_factory=set, description="All variables written during cell execution"
    )
    rebound_same: Set[str] = Field(
        default_factory=set,
        description=(
            "Subset of writes that rebound a name to the identical module, class "
            "or function it already held (a re-executed import). Recorded by TrackingDict; the "
            "enforcer decides whether such a write is dropped (an earlier cell is "
            "the importer), kept as idempotent (this cell re-ran), or real."
        ),
    )
    rebound: Set[str] = Field(
        default_factory=set,
        description=(
            "Subset of writes whose binding after the cell is a different object from "
            "the one bound before it (or the name was unbound before or is deleted "
            "after). Diff-derived write locations are not recorded for these: the "
            "Var(x) write already conflicts with every read of x, and comparing the "
            "columns of the old and new value only describes how the cell's result "
            "differs from whatever value some earlier cell left in x."
        ),
    )
    idempotent_writes: Set[str] = Field(
        default_factory=set,
        description=(
            "Writes classified by the enforcer as idempotent module rebindings by "
            "this same cell: they stay in Wᵢ for the ordering predicates but do "
            "not propagate staleness and are not backward mutations, because "
            "module identity is exact value equality."
        ),
    )
    absent_reads: Set[str] = Field(
        default_factory=set,
        description=(
            "Names in reads_before_writes that were looked up while unbound, before "
            "the cell bound them, if it did (failed lookup, membership test). They "
            "are reads for staleness and ordering (NoReadAboveWrite), but not reads "
            "of a defined variable for WriteAboveRead, and NoReadAndWrite does not "
            "pair them with the cell's own binding (`try: x / except NameError: "
            "x = 0`): a fresh run with no writer above takes the same path."
        ),
    )
    absent_column_reads: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description=(
            "Columns in column_reads_before_writes that did not exist when read "
            "(d.loc[rows, 'new'] = v creates them), keyed by variable path. Reads "
            "for NoReadAndWrite, staleness and ordering, not for WriteAboveRead."
        ),
    )
    column_reads_before_writes: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description="DataFrame columns read before written, keyed by variable path",
    )
    column_writes: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description="DataFrame columns written, keyed by variable path",
    )
    structural_reads: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description=(
            "Structural attributes/methods accessed, keyed by variable path. "
            "When code accesses df.columns, df.shape, df.describe(), etc., "
            "these are recorded here. The diff then requires structural "
            "equality for these variables, not just column value equality. "
            "e.g., {'df': {'columns', 'shape'}, 'data[\"train\"]': {'describe'}}"
        ),
    )
    column_membership_reads: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description=(
            "Subset of column_reads_before_writes whose only read was the "
            "membership test of a pandas attribute assignment to an existing "
            "column (`df.c = v`), where c is still a column after the cell. "
            "NoReadAndWrite does not count these reads; they stay in Rᵢ for "
            "every other predicate. FORMAL_DEVELOPMENT.md §3.2."
        ),
    )
    structural_reads_post_col_writes: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description=(
            "For each DataFrame path with a Cols(d) read, the columns the cell "
            "had already written at every such read (`df['c'] = 1; df.head()` "
            "gives {'df': {'c'}}). Those reads observed the cell's own writes, so "
            "NoReadAndWrite ignores Col(d, c) ▷ Cols(d) for them; the reads stay "
            "in Rᵢ for every other predicate. FORMAL_DEVELOPMENT.md §3.2."
        ),
    )
    structural_reads_post_cols_write: Set[str] = Field(
        default_factory=set,
        description=(
            "DataFrame paths whose column set or a column dtype the cell had "
            "already changed at every Cols(d) read of them. NoReadAndWrite "
            "ignores Cols(d) ▷ Cols(d) for them. FORMAL_DEVELOPMENT.md §3.2."
        ),
    )
    row_mutations: Set[str] = Field(
        default_factory=set,
        description="Variable paths of DataFrames that had rows added or removed",
    )
    index_mutations: Set[str] = Field(
        default_factory=set,
        description="Variable paths of DataFrames that had their index mutated",
    )
    dtype_changes: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description="Variable path → columns whose dtype changed",
    )
    column_deletions: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description="Variable path → columns that were deleted",
    )
    column_set_writes: Set[str] = Field(
        default_factory=set,
        description="Variable paths of DataFrames whose column set changed in place (Cols(d) write)",
    )
    file_reads_before_writes: Set[str] = Field(
        default_factory=set,
        description="Absolute file paths read before being written in this cell",
    )
    file_writes: Set[str] = Field(
        default_factory=set,
        description="Absolute file paths written during cell execution",
    )

    def get_rbw_vars(self) -> Set[str]:
        """Return read-before-write variables as a set."""
        return set(self.reads_before_writes)

    def get_column_rbw_sets(self) -> Dict[str, Set[str]]:
        """Return column RBW data with sets instead of lists."""
        return {k: set(v) for k, v in self.column_reads_before_writes.items()}

    def has_structural_read(self, var_path: str) -> bool:
        """Check if any structural attribute was read for a variable."""
        return bool(self.structural_reads.get(var_path))

    def has_column_structure_read(self, var_path: str) -> bool:
        """
        Check if column-revealing attributes were read.

        These include: columns, keys, iter, dtypes, T, axes, describe,
        to_dict, info, head, tail, sample, select_dtypes, etc.

        If any of these were accessed, adding columns should be detected.
        """
        attrs = self.structural_reads.get(var_path, set())
        column_revealing = {
            'columns', 'keys', 'iter', 'dtypes', 'T', 'axes', 'values',
            'describe', 'to_dict', 'info', 'head', 'tail', 'sample',
            'select_dtypes', 'to_records', 'memory_usage',
        }
        return bool(attrs & column_revealing)

    def has_row_structure_read(self, var_path: str) -> bool:
        """
        Check if row-revealing attributes were read.

        These include: index, len, shape, size, empty

        If any of these were accessed, adding/removing rows should be detected.
        """
        attrs = self.structural_reads.get(var_path, set())
        row_revealing = {'index', 'len', 'shape', 'size', 'empty'}
        return bool(attrs & row_revealing)

    def to_json_friendly(self) -> Dict[str, Any]:
        """
        Return dict with sorted lists instead of sets for JSON serialization.

        This is the canonical format for sending tracking data to the frontend.

        Returns:
            Dict with keys: reads, writes, column_reads, column_writes, structural_reads
        """
        return {
            "reads": sorted(self.reads_before_writes),
            "writes": sorted(self.writes),
            "column_reads": {k: sorted(v) for k, v in sorted(self.column_reads_before_writes.items())},
            "column_writes": {k: sorted(v) for k, v in sorted(self.column_writes.items())},
            "structural_reads": {k: sorted(v) for k, v in sorted(self.structural_reads.items())},
            "file_reads": sorted(os.path.relpath(p) for p in self.file_reads_before_writes),
            "file_writes": sorted(os.path.relpath(p) for p in self.file_writes),
        }

    def get_read_variables(self) -> Set[str]:
        """
        Get all variables that were read during cell execution.

        Combines:
        - Variables with column reads
        - Variables with structural reads
        - Variable-level reads

        Returns:
            Set of variable names that were read
        """
        variables = set()
        variables.update(self.column_reads_before_writes.keys())
        variables.update(self.structural_reads.keys())
        variables.update(self.reads_before_writes)
        return variables

    model_config = ConfigDict(frozen=False)  # Allow modification after creation

    def get_written_variables(self) -> Set[str]:
        """
        Get all variables that were written during cell execution.

        Returns:
            Set of variable names that were written
        """
        return set(self.writes)


class ExecutionProfile(BaseModel):
    """
    Profiling and timing data for cell execution.

    Captures performance information including execution duration,
    Scalene profiler output, and type information for variables
    before and after execution.

    Attributes:
        duration: Execution time in seconds
        profile: Scalene profiler output (empty if profiling disabled)
        env: Variable types before execution (name -> type string)
        env_after: Variable types after execution (name -> type string)
    """

    duration: float = Field(..., description="Execution time in seconds")
    profile: str = Field(default="", description="Scalene profiler output")
    env: Dict[str, str] = Field(
        default_factory=dict, description="Variable types before execution"
    )
    env_after: Dict[str, str] = Field(
        default_factory=dict, description="Variable types after execution"
    )


class ExecutionContext(BaseModel):
    """
    Pre-execution state and configuration for a cell.

    Captures all the context needed to execute a cell, extracted
    from the execution request parameters. This allows clean
    separation between request parsing and execution logic.

    Attributes:
        cell_id: Unique identifier for the cell being executed
        code: The code to execute (with directives stripped)
        timeout: Execution timeout in seconds
        original_code: Original code before directive parsing
    """

    model_config = ConfigDict(frozen=False)

    cell_id: Optional[str] = Field(None, description="Cell identifier")
    code: str = Field(..., description="Code to execute")
    timeout: float = Field(..., description="Execution timeout in seconds")
    original_code: str = Field(..., description="Original code before parsing")

    @property
    def has_cell_magics(self) -> bool:
        """Check if code contains cell magics."""
        return self.code.startswith("%") or "\n%" in self.code

    @property
    def has_shell_magics(self) -> bool:
        """Check if code contains shell commands."""
        return self.code.startswith("!") or "\n!" in self.code

    @property
    def should_profile(self) -> bool:
        """Check if this cell should be profiled."""
        return (
            self.cell_id is not None
            and not self.has_cell_magics
            and not self.has_shell_magics
        )
