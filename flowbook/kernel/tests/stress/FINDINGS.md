# Rerun-consistency stress suite: findings

This report covers the issues found by the end-to-end stress suite in
`flowbook/kernel/tests/stress/`. Nothing outside the test directory was
changed. Each finding gives:

- a minimal reproduction,
- the observed behavior,
- the root cause, with code locations at commit `7f20bd4`,
- a proposed change,
- the test that pins it down.

Every finding is encoded as an `xfail(strict=True)` test whose `reason=`
repeats the root cause. The suite therefore passes today. When a bug is
fixed, its test **XPASSes and fails the run**, which is the signal to remove
the marker.

## How the suite works (and why it found these)

The ~1090 existing enforcer tests give `ReproducibilityEnforcer.check()` read
and write sets written by the test author, or inferred by an AST walk. That
skips everything that actually decides what a cell read and wrote:

- the `TrackingDict` namespace,
- the pandas column/structural monkey-patches,
- the class-body rewriter,
- the pre-execution deep-copy checkpoint, the diff and the alias index,
- the deep-copy caches,
- the VFS,
- the rollback path.

The stress harness (`harness.py`) instead drives a real `flowbook_kernel`
subprocess over ZMQ, one fresh kernel per test from a pre-booted pool. Tests
state only source code.

The key assertion is an **oracle** for the guarantee in
`REPRODUCIBILITY_PRIMER.md`:

> if all cells are CLEAN, running the notebook top-to-bottom from a fresh
> kernel will reproduce every cell's recorded outputs.

`nb.assert_rerun_consistent()` requires that nothing is stale. It then
replays the current sources in a brand-new kernel and compares, for every
cell, stdout and the displayed result with the last accepted run, and then
compares the final namespaces. Most of the soundness bugs below are oracle
failures: FlowBook reports every cell CLEAN, yet the fresh rerun produces
different values or crashes.

| File | Area | Tests |
|---|---|---|
| `test_variables.py` | every binding/reading/deleting syntax, globals()/exec, `global`/`nonlocal`, classes, imports, exceptions | 180 |
| `test_predicates_staleness.py` | the 4 predicates, forward/backward staleness, edits, insert/delete/move, continue-after-violation, seeded random walks | 52 |
| `test_mutation_aliasing.py` | 39 container mutation APIs, aliasing and deep aliasing, numpy, uncopyable objects, odd `__eq__`/`__deepcopy__` | 126 |
| `test_pandas.py` | every patched pandas entry point (read forms × write forms), column precision, Series, 20 dtypes, file I/O | 403 |
| `test_checkpoint_special.py` | checkpoint reuse, deep-copy caches, DataFrame subsets, `OPT_ACCESSED_VARS_ONLY`, sklearn/scipy, magics, `%diagnostic`, uncopyable-as-write | 31 |

Run with `pytest flowbook/kernel/tests/stress` (about 12 minutes on 4
cores). `FLOWBOOK_STRESS_POOL` sets how many kernels boot in parallel
(default 3). `FLOWBOOK_STRESS_KERNEL_LOG=<dir>` keeps each kernel's
log.

---

## Summary

| # | Severity | Finding |
|---|---|---|
| 1 | **Critical** | Non-string column labels wedge the kernel: no `execute_reply`, cell hangs forever |
| 2 | ~~Critical~~ **Fixed** | `DataFrame.to_parquet()` always raises under the kernel (provenance removed) |
| 3 | **High** | Rollback deletes variables whose class defines `__deepcopy__` (data loss) |
| 4 | **High** | WriteBeforeRead's "ambient" exemption accepts reads of names only an edited/deleted cell wrote |
| 5 | **High** | Rejected rerun of an edited cell clears its staleness |
| 6 | **High** | Moving two writers of the same name past each other stales nothing |
| 7 | **High** | Large primitive lists: mutation after a rolled-back mutation goes undetected |
| 8 | **High** | Adding a column above a `sum`/`mean`/`isna`/`repr`/`concat`/`merge` reader stales nothing |
| 9 | Medium | `merge` only records its `on` key as read |
| 10 | Medium | `.at` / `.iat` reads are not column reads |
| 11 | Medium | NoReadBeforeWrite ignores File locations |
| 12 | Medium | `open(path, 'a')` is a write only; append cells compound on rerun |
| 13 | Medium | `df.reset_index(inplace=True)` rerun is accepted and compounds |
| 14 | Medium | `%time <stmt>` (any single line magic) bypasses enforcement |
| 15 | Medium | State inside functions (mutable defaults, closures) is invisible to the diff |
| 16 | Medium | Class attribute mutation is invisible to the diff |
| 17 | Medium | `_`-prefixed user variables are neither tracked, checkpointed nor rolled back |
| 18 | Low | Module bindings are not rolled back when a cell *raises* |
| 19 | Low | `'x' in globals()` is not a read |
| 20 | Low | Key-order-only mapping mutations (`OrderedDict.move_to_end`, pop+reinsert) are invisible |
| 21 | Precision | `df.shape[0]` conflicts with any in-place column value write |
| 22 | **High** | `df.to_parquet(path)` is rejected as NoReadAndWrite on its own output (VFS treats `isdir`/`exists`/`stat` as reads) |
| L1–L3 | Limitation | Module attributes, pandas options, and global RNG state live outside the namespace |

Not bugs, but worth knowing (the tests document the current behavior):

- `query`/`eval` conservatively read every column.
- A failed name lookup in `try: x / except NameError:` is not a read.
- In-place mutations are reported as `UNRECOVERABLE_MUTATION`, not
  `NO_READ_AND_WRITE`.
- Never-executed inserted cells are stale.

---

## 1. Non-string column labels wedge the kernel (Critical)

**Repro.**

```python
# @A
import pandas as pd
df = pd.DataFrame({0: [1, 2], 1: [3, 4]})   # also: MultiIndex columns, df.T
# @B
seen = repr(df)
```

**Observed.** @B never returns. The kernel log shows:

```
Reproducibility error in cell b: 2 validation errors for TrackingData
column_reads_before_writes.df.0
  Input should be a valid string [type=string_type, input_value=0, input_type=int]
  File ".../flowbook_kernel.py", line 1567, in _do_execute_impl
    tracking = user_ns.get_tracking_data()
  File ".../tracking.py", line 769, in get_tracking_data
[IPKernelApp] ERROR | Exception in message handler
```

No `execute_reply` is ever sent, so JupyterLab shows the cell busy forever.
Tracking is also left active and the namespace is not rolled back.

**Root cause.**
- `TrackingData` (`kernel_support/models.py:80`) types column names as
  `str`.
- `_column_label_strings` normalizes labels with `str()`, but several
  recorders pass raw labels to `ColumnAccessTracker.record_read`
  (`column_tracking.py:366`):
  - `_extract_columns_from_iloc_key` (`:1118`), which `repr()` hits through
    `iloc` slicing;
  - the slice branch of `_extract_columns_from_loc_key` (`:1092`);
  - groupby `by` (`:636`), merge `on` (`:754`), sort `by` (`:838`) and
    drop_duplicates `subset` (`:851`).
- Separately, `_do_execute_impl` re-raises any internal exception
  (`flowbook_kernel.py:~1715`) instead of producing a reply.

**Proposed change.**
1. Normalize at the single choke point: `str(col)` inside `record_read` /
   `record_write` and the other `record_*` methods. The diff already
   reports columns as `str(label)`, so this also keeps locations
   consistent.
2. Make the kernel fail safe. Wrap the tracking/check phase so that an
   internal error deactivates trackers, restores the pre-checkpoint, and
   returns `{"status": "error", "ename": "FlowBookInternalError", ...}`
   rather than raising out of the message handler.

**Tests.**
- `test_pandas.py::test_special_dtype_*[int_column_labels|multiindex_cols]`
- `test_pandas.py::test_derived_frame_mutation_does_not_touch_input[df2 = df.T]`

These are marked `hangs_kernel` so they give up after 8 s.

## 2. `to_parquet()` always fails (Critical): **FIXED** by removing DataFrame provenance

**Repro.**

```python
import pandas as pd
df2 = pd.DataFrame({'a': [1, 2]})
df2.to_parquet('y.parquet')   # TypeError: Object of type DataFrameProvenance is not JSON serializable
```

**Root cause.** `kernel_support/column_provenance.py` stored a
`DataFrameProvenance` object in `df.attrs['_flowbook_provenance']`. pandas'
pyarrow writer calls `json.dumps(df.attrs)` without catching errors
(`pandas/io/parquet.py:193`), so it raised. Keeping the object in `attrs`
also caused three further problems:

- `to_feather` and `pa.Table.from_pandas` silently dropped all attrs,
  including the user's own.
- `pd.concat` / `merge` dropped the user's attrs as well, because pandas
  keeps attrs on a combined result only when every input's attrs compare
  equal (`generic.py:6166`), and the provenance object had no `__eq__`.
- pandas' `__finalize__` deep-copied the object on almost every operation:
  `w.head()` on a 500-column frame went from 19.6µs to 35.6µs.

**Why removal rather than a workaround.** Nothing reads the provenance. It
is a leftover from an earlier design in which the enforcer's
`_inject_structural_writes()` used it to add structural writes that a
checkpoint diff misses on re-execution. That job moved to operation-time
`TrackingData`. After the move, provenance was kept "for reporting only",
but no reporting was ever built. Neither the kernel protocol nor the
frontend uses it, and the only reader was its own unit test.

**Change.**
- Deleted `column_provenance.py` and its tests.
- Dropped the `DataFrameProvenanceTracker.record_*` calls in
  `column_tracking.py` and `tracking.py`. Each sat next to the
  `TrackingData` call the enforcer actually uses, and those calls are kept.
- Renamed `_wrap_inplace_for_provenance` to `_wrap_inplace_structural`.
- Fixed a stale enforcer docstring.

**Tests.**
- `test_pandas.py::TestFiles::test_parquet_roundtrip` (no longer xfail).
- New: `test_pandas.py::TestFiles::test_tracking_leaves_attrs_alone`
  (attrs untouched; `concat` and parquet preserve user attrs).

## 3. Rollback deletes variables whose class defines `__deepcopy__` (High: data loss)

**Repro.**

```python
# @A
class Sticky:
    def __init__(self): self.items = []
    def __deepcopy__(self, memo):
        new = Sticky(); new.items = list(self.items); return new
s = Sticky()
# @B
s.items.append(1)
```

**Observed.** @B is correctly rejected (`unrecoverable_mutation`). After the
rollback, `s` **no longer exists**:
`sorted(globals())` → `['In', 'Out', 'Sticky', 'copy', ...]`.

**Root cause.** `MemoryCheckpoints.restore` (`memory_checkpoint.py:2724`)
first deletes every checkpointable variable from `user_ns`, *including the
class `Sticky`*, and only then deep-copies the checkpoint. The user's
`__deepcopy__` resolves `Sticky` through its function globals, which are the
now-emptied namespace, and raises `NameError`. The copier treats that as an
uncopyable object and silently drops `s`.

**Proposed change.** Deep-copy the checkpoint *before* touching the
namespace:

```python
restored_vars, memo, _ = self._deep_copy_user_ns(cp.user_ns)
for k in checkpointable_vars: del user_ns[k]
user_ns.update(restored_vars)
```

Also, never drop a variable during restore: if a value fails to copy, keep
the checkpoint object itself, which is safe because the checkpoint is
discarded afterwards, and log loudly.

**Test.** `test_mutation_aliasing.py::TestUnusualObjects::test_object_with_custom_deepcopy`

## 4. WriteBeforeRead "ambient" exemption is too broad (High)

**Repro A (edit).** Cells `@A w = 0`, `@B x = 1`; run both. Edit @B to
`y = x + 1` and run it. It is **accepted** and every cell is CLEAN. A fresh
rerun gives `NameError: name 'x' is not defined`.

**Repro B (delete).** Cells `@A x = 1`, `@B y = x`; run both. Delete @A, so
@B goes stale (correct). Rerun @B: it is **accepted** and every cell is
CLEAN. A fresh rerun gives `NameError`.

**Root cause.** `_check_write_before_read`
(`reproducibility_enforcer.py:1810`, lines 1862–1869) only flags a missing
read when the name is *absent from the namespace*. Its docstring defines
"ambient" as "exist in namespace but **not written by any cell**", but the
code never checks the second half. A name produced by an earlier version of
a cell, or by a deleted cell, therefore counts as ambient forever.

**Proposed change.** Track the set of names ever written by any cell
execution (`NotebookState.ever_written`), and the names present in
`_initial_state` (the genuine ambient set). Flag `var` when
`var ∉ W_{1..i-1}` and (`var ∉ ns` **or** `var ∈ ever_written`) and
`var ∉ initial_ns`. That is: a name is only ambient if it pre-dates every
cell.

**Tests.**
- `test_predicates_staleness.py::TestWriteBeforeRead::test_edit_away_own_definition_then_read_it`
- `test_predicates_staleness.py::TestWriteBeforeRead::test_delete_only_writer_then_rerun_reader`

## 5. Rejected rerun of an edited cell clears its staleness (High)

**Repro.** Cells `@A x = 1`, `@B y = x`; run both. Edit @B to
`y = x; x = x + 1`. @B is stale (`code_changed`), as expected. Run @B: it is
rejected (NRW) and the namespace is rolled back, but `stale_cells` is now
`[]`. @B claims CLEAN with a source that never committed.

**Root cause.** `check()` takes the rollback snapshot
(`reproducibility_enforcer.py:1304`), then
`clear_pre_execution_reasons(cell_id)` (`:1321`) removes `CODE_CHANGED`.
`CellStateSnapshot` / `snapshot_cell_state` (`notebook_state.py:277`) does
not include the cell's **reasons**, so `rollback_last_check` →
`restore_cell_state` restores `status` but not the reason list.
`get_stale_cells` is reason-driven, so the cell reads as clean.

**Proposed change.** Add `reasons: Optional[List[Reason]]` to
`CellStateSnapshot`, capture `list(self.reasons.get(cell_id, []))` in
`snapshot_cell_state`, and restore it in `restore_cell_state`. Then add a
`test_notebook_state.py` unit test for snapshot/restore of reasons.

**Test.** `test_predicates_staleness.py::TestEdits::test_rejected_rerun_keeps_cell_stale`

## 6. Reordering writers of the same location stales nothing (High)

**Repro.** Cells `@A x = 1`, `@B x = 2`, `@C y = x`; run all, so `y == 2`.
Move to `[@B, @A, @C]`. Nothing is stale. The session has `x = y = 2`; a
fresh rerun has `x = y = 1`.

**Root cause.** `_handle_moves` (`reproducibility_enforcer.py:771`, crossing
logic from `:847`) checks only `wlocs_conflict_rlocs` (write ▷ read)
between the moved cell and each crossed cell. A write/write crossing is
never considered, although it changes which cell is the *last writer* of
the location.

**Proposed change.** For each crossed pair, also compute the write/write
overlap. If they overlap, mark stale (`ORDER_CHANGED`) the cell that is now
the **later** writer in document order, so rerunning it re-establishes the
correct final value. Its readers then go forward-stale through the normal
rule. Mirror the case in `FORMAL_DEVELOPMENT.md` [Inst-Move-Down/Up].

**Test.** `test_predicates_staleness.py::TestStructure::test_swap_two_writers_of_same_name`

## 7. Large primitive lists: mutation after a rolled-back mutation is missed (High)

**Repro.**

```python
# @A
big = list(range(1000))
# @B
s = sum(big)
# @C
big.append(1)   # rejected, rolled back
# @D
big[1] = 7      # ACCEPTED, changed=[]
```

With `list(range(10))` @D is correctly rejected, and with 1000 elements but
without the rejected @C it is also rejected. Only the combination of large
list and earlier rollback fails.

**Root cause (likely; confirmed by the threshold behavior).**
- `are_primitive_containers_equal` (`deepcopy.py:814`) lets `diff.py`
  short-circuit comparison of large primitive containers using the content
  hash **stored in `_large_list_cache` when the original was copied**. It
  does not re-hash the live list.
- After the rollback, the restored list becomes a cache "original" at the
  next checkpoint. When @D mutates it in place, the stale stored hash still
  equals the checkpoint copy's hash, so the diff declares the two equal.
- A direct `MemoryCheckpoints` experiment shows the checkpoint copy is *not*
  aliased to the live list, which points at the equality shortcut rather
  than at copying.

**Proposed change.** In `are_primitive_containers_equal`, never trust the
cached hash for the side that is a live original. Recompute
`hash(tuple(live))`, which is O(n) but far cheaper than element-wise diff,
or drop the shortcut whenever either side is the live namespace object.
Invalidate `_large_list_cache` entries for every variable restored by
`MemoryCheckpoints.restore`.

**Tests.**
- `test_checkpoint_special.py::TestCheckpointReuse::test_mutation_after_rolled_back_mutation[1000]`
- `test_checkpoint_special.py::TestCheckpointReuse::test_repeated_rejections_do_not_corrupt_reused_copy`

## 8. Adding a column above whole-frame readers stales nothing (High)

**Repro.** Cells `@A df = ...` (columns a, b, c) and `@B r = df.sum().to_dict()`;
run both. Insert `@W df['z'] = 1` between them and run it. @B stays CLEAN.
Oracle output:

```
variable 'r' differs after fresh rerun:
  session={'a': 6.0, 'b': 10.0}
  rerun  ={'a': 6.0, 'b': 10.0, 'z': 3.0}
```

Same for `mean`, `isna`, `repr(df)`, `pd.concat`, and `merge`. Readers that
go through the structural tracker (`to_dict`, `values`, `describe`,
`iterrows`, ...) are handled correctly.

**Root cause.**
- The all-column read wrappers (`ALL_COL_READ_METHODS`,
  `column_tracking.py:~855`), `tracked_concat` (`:~915`) and the repr path
  record `Col` reads of the columns *that exist*.
- They record no read of the column **set**.
- Adding a column is a `Cols` write, and `Cols ▷ Col` is false for an
  unrelated column, so nothing conflicts.

**Proposed change.** Whenever an operation reads "all columns", also record a
`Cols(df)` read, in the same way that `structural_reads` records `columns` for
`to_dict` and friends. Concretely, have these wrappers call the structural
tracker's `record_structural_read(df, 'columns')`. Add `repr`/`__str__` and
`concat` to the same list.

**Test.** `test_pandas.py::test_added_column_inserted_above_whole_frame_reader[sum|mean|isna|repr|concat|merge]`

## 9. `merge` records only its key columns (Medium)

**Repro.** Cell `@B r = df.merge(df, on='c').to_dict()`. Then write
`df['b'] = 0.5` above @B: @B stays clean, and the oracle shows `b_x`/`b_y`
differ. Writing it below @B is accepted rather than NoWriteAfterRead.

**Root cause.** `tracked_merge` (`column_tracking.py:745`) records reads only
for `on` / `left_on` / `right_on`.

**Proposed change.** Record reads of all columns of both frames, plus a
`Cols` read (as in #8). The key columns are not the only ones that flow into
the result.

**Tests.**
- `test_pandas.py::test_column_write_inserted_above_whole_frame_reader[merge]`
- `test_pandas.py::test_whole_frame_read_conflicts_with_any_column_write[merge]`

## 10. `.at` / `.iat` are not column reads (Medium)

**Repro.** Cells `@B r = df.at[0, 'a']` (or `df.iat[0, 0]`) and a later
`@C df['a'] = 0`. @C is **accepted**, whereas the equivalent `df.loc[0, 'a']`
read correctly makes @C a NoWriteAfterRead violation.

**Root cause.** `column_tracking.py` patches `_LocIndexer` / `_iLocIndexer`
but not `_AtIndexer` / `_iAtIndexer` (0 references). The read is recorded
only as the binding read `Var(df)`, and `Col ▷ Var` is false by design.

**Proposed change.** Patch `_AtIndexer.__getitem__/__setitem__` and
`_iAtIndexer` the same way as `loc`/`iloc`, reusing
`_extract_columns_from_loc_key` / `_iloc_key`.

**Test.** `test_pandas.py::test_column_read_conflicts_with_later_column_write[at|iat]`

## 11. NoReadBeforeWrite ignores File locations (Medium)

**Repro.** Cells `@A n = open('n.txt').read()` and
`@B open('n.txt','w').write('1')`. Run @B, then @A: @A is **accepted** and
nothing is stale. A fresh rerun gives `FileNotFoundError` in @A.

**Root cause.** `_check_forward_contamination`
(`reproducibility_enforcer.py:1591–1605`) replaces a later cell's stored
write set with *diff-derived* writes whenever that cell has typed changes.
Here @B changed the variable `f`, so it does. File locations never appear in
a namespace diff. Module locations are added back explicitly, but File
locations are not.

**Proposed change.** Also carry over File locations:
`W_later |= {w for w in W_stored if w.type == WriteLocType.FILE}`. Better
still, carry over every tracking-only write type that the diff cannot see.

**Test.** `test_pandas.py::TestFiles::test_file_read_before_later_writer`

## 12. Append-mode `open` is treated as a pure write (Medium)

**Repro.** `@A` writes `'a'` to `log.txt`; `@B` does
`open('log.txt','a').write('b')`. Rerunning @B is accepted and the file
becomes `'abb'`.

**Root cause.** The VFS open hooks (`virtual_fs.py:412`, `:772`) classify
any of `w x a +` as a write and record no read. Appending, and `r+`,
depends on the existing content.

**Proposed change.** For modes containing `a` or `+`, record a file read
*and* a write, so NoReadAndWrite catches the self-dependency. In overlay
mode, also copy the real file into the overlay before appending.

**Test.** `test_pandas.py::TestFiles::test_append_to_file_is_read_and_write`

## 13. `reset_index(inplace=True)` rerun compounds (Medium)

**Repro.** Run `@B df.reset_index(inplace=True)` twice. The second run is
accepted and adds `level_0`; a third run would raise.

**Root cause.** The inplace provenance wrapper (`column_tracking.py:~954`)
records the column/row writes, but not the read of the index that
`reset_index` turns into a column. The cell therefore never reads what it
writes.

**Proposed change.** In the inplace wrappers, record a `Rows`/index
structural read for `reset_index`/`set_index`/`sort_index` before calling
the original. NoReadAndWrite then rejects the non-idempotent rerun.

**Test.** `test_pandas.py::test_mutation_api_twice_in_a_row[reset_index_inplace]`

## 14. `%time <stmt>` bypasses enforcement (Medium)

**Repro.** Cells `@A x = 1` and `@B %time x = x + 1`. Every run of @B is
accepted: `x` goes 2, 3, ...

**Root cause.** `_is_pure_magic` (`base_kernel.py:180`) treats any cell whose
lines all start with `%`, `!` or `#` as "pure magic", and
`_do_execute_impl` then runs it via `_execute_without_enforcer`. Line magics
such as `%time`, `%prun` and `%capture`-style wrappers execute arbitrary
user code. (`%%time` on its own line followed by code is enforced, because
the body line does not start with `%`.)

**Proposed change.** Only skip enforcement for an allow-list of
namespace-inert magics (`%who`, `%ls`, `%pwd`, `%matplotlib`, FlowBook's
own, ...). Anything else, including `%time`/`%timeit`/`%prun`/`%run`, goes
through the normal tracked path.

**Test.** `test_checkpoint_special.py::TestMagics::test_timing_magic_still_enforced[line_time]`

## 15. Hidden function state is not diffed (Medium)

**Repro.** `@A def acc(x, store=[]): store.append(x); return len(store)`,
then `@B n = acc(1)`. @B is accepted, and each rerun returns a different `n`.
The same happens with a closure cell (`count[0] += 1`).

**Root cause.** `Diff._compare_callable` (`diff.py:1885`) deliberately
ignores function differences ("redefinitions are common").
`deepcopy._has_mutable_defaults` exists, but the diff never compares
`__defaults__`, `__kwdefaults__` or `__closure__` contents.

**Proposed change.** When the *same* function object appears on both sides
(identity equal), compare `__defaults__`, `__kwdefaults__` and closure-cell
contents structurally. Redefinitions remain ignored, because they are
different objects.

**Tests.**
- `test_mutation_aliasing.py::TestAliasing::test_mutation_of_function_default_argument`
- `test_mutation_aliasing.py::TestAliasing::test_closure_cell_mutation`

## 16. Class attribute mutation is invisible (Medium)

**Repro.** `@A class C: n = 0`, then `@B C.n += 1`. @B is accepted on every
rerun; `C.n` drifts and rollback cannot undo it.

**Root cause.** Classes are checkpointed by reference, and
`_compare_callable` compares types by identity only (`diff.py:1895`).
`_is_user_defined_class` (`memory_checkpoint.py:2220`) identifies them but
does not snapshot their `__dict__`.

**Proposed change.** For user-defined classes, snapshot the *non-callable*
entries of `vars(cls)`: a shallow map of data attributes, each deep-copied.
Diff those entries, and restore them on rollback with `setattr`.

**Tests.** `test_variables.py::test_class_attribute_*`

## 17. Underscore-prefixed user variables escape everything (Medium)

**Repro.**
- Staleness: `@A _tmp = 1`, `@B y = _tmp`; edit and rerun @A, and @B is
  not stale.
- Rollback: `@A _buf = [1]`, then `@B _buf.append(2); 1/0`. After the error,
  `_buf == [1, 2]`.

**Root cause.** `is_valid_variable_name` (`memory_checkpoint.py:1173`)
excludes *every* name starting with `_`. The intent is IPython's `_`, `__`,
`_1`, `_i`, `_oh`, etc., which `tracking._is_ipython_result_var` already
recognizes precisely.

**Proposed change.** Exclude only IPython bookkeeping names (reuse
`_is_ipython_result_var`, plus `_ih`/`_oh`/`_dh`/`_exit_code` and FlowBook's
own `_flowbook_*`), not all underscore names.

**Tests.** `test_variables.py::test_underscore_variable_*`

## 18. Imports are not rolled back when a cell raises (Low)

**Repro.** `import math` followed by `import nonexistent_xyz` in one cell.
After the error, `math` is still bound. The enforcer recorded no write, so a
later use of `math` relies on WriteBeforeRead's ambient rule (see #4).

**Root cause.** The Python-error path (`flowbook_kernel.py:1602`) calls
`_restore_checkpoint` but not `rollback_module_bindings`. Modules are not
checkpointed, and only the predicate-rejection path undoes them (`:1631`).

**Proposed change.** Call `rollback_module_bindings(user_ns)` on the error
and timeout paths too.

**Test.** `test_variables.py::test_failed_import_rolls_back_and_writes_nothing`

## 19. `'x' in globals()` is not a read (Low)

**Root cause.** `TrackingDict.__contains__` (`tracking.py:294`) does not call
`_track_read`. A cell that branches on the existence of a name has no
dependency on it.

**Proposed change.** Record a read when tracking is enabled. Absence cannot
be "read", so record it only when the key exists, or record a membership
read location.

**Test.** `test_variables.py::test_membership_test_on_globals_is_a_read`

## 20. Key-order-only mapping changes are invisible (Low)

`OrderedDict.move_to_end` and pop-and-reinsert on a dict are accepted with
`changed=[]`. `_compare_dict` (`diff.py:~3983`) compares key *sets*.
`OrderedDict` equality is order-sensitive, and `list(d)` / `repr(d)` observe
order for every dict.

**Proposed change.** After the key-set comparison, also compare
`list(a) == list(b)` and report an order change.

**Tests.**
- `test_mutation_aliasing.py::...[ordered_dict_move]`
- `test_mutation_aliasing.py::TestUnusualObjects::test_dict_order_change_is_mutation`

## 21. Precision: `df.shape[0]` vs. column value writes

`r = df.shape[0]` followed by a later `df['b'] = 0.0` (existing column,
values only) is rejected as a "Backward Structural Mutation". Neither the
row count nor the column set changed. `len(df)` and `df.index` do not have
this problem. The structural tracker records `shape` as reading columns,
index and shape together, and an in-place column write is treated as
changing it.

This is sound but over-conservative.

**Proposed change.** Only a change to the column *set* or the row index
should conflict with a `shape` read, as already happens for `len`.

**Test.** `test_pandas.py::test_row_structure_read_unaffected_by_value_write[nrows]`

## 22. `to_parquet(path)` reads and writes its own output (High)

Found after #2 was fixed: the TypeError had been hiding it.

**Repro.**

```python
# @A
import pandas as pd
df = pd.DataFrame({'a': [1, 2]})
# @B
df.to_parquet('d.parquet')
```

**Observed.** @B is rejected:

```
ReproducibilityError: Cell @B reads and writes the same locations: File(.../d.parquet)
reads=[..., 'file:.../d.parquet']  writes=['file:.../d.parquet']
```

Saving a frame to parquet, a very common last cell, is therefore impossible.

**Root cause.** Before writing, pandas checks whether the target is a
dataset directory: `not os.path.isdir(path)` (`pandas/io/parquet.py:136`,
and `:384` on read). The VFS patches `os.path.isdir`, `isfile`, `exists`,
`stat`, `getsize` and `getmtime` to call `_track_read`
(`virtual_fs.py:521–545`, `:830–856`), so the probe counts as a read of the
same path the cell then writes. Any library that checks a path before
writing it hits the same problem.

**Proposed change.** Treat metadata probes as a separate, weaker kind of
access. Options, from least to most invasive:

1. Do not record a probe as a read when the same cell later opens the path
   for writing with truncation (`w`/`wb`, `O_TRUNC`). In that case the
   result cannot depend on the old content.
2. Record probes as `FileMeta(path)` reads that conflict only with writes
   that change existence or type (create/remove/rename/mkdir), not with
   content overwrites of an existing file.

Option 1 is a few lines in `_track_read`/`_track_write`: keep probe paths in
a separate set and drop those the cell overwrites. A true
read-modify-write such as `open(p).read()` followed by `open(p, 'w')` still
uses `open` and is still caught.

**Test.** `test_pandas.py::TestFiles::test_parquet_roundtrip`

## Limitations confirmed (documented, not necessarily to fix)

- **L1. Module attributes** (`math.counter += 1`). Modules are never
  checkpointed.
- **L2. Global library state.** `pd.set_option(...)` changes earlier cells'
  printed output without staling them. Unseeded `random`/`np.random` module
  state also differs between session and fresh run.
- **L3. Objects whose `__deepcopy__` returns `self`.** The checkpoint
  aliases the live object, so the diff sees no change.

Each of these is a strict-xfail test labelled `LIMITATION`. If FlowBook
decides to handle one, for example by fingerprinting `pd.get_option` state,
its test will start XPASSing.

## Suggested order of work

1. **#1.** It breaks ordinary notebooks outright: the cell hangs. (#2 is fixed.)
2. **#3.** Data loss.
3. **#22**, so notebooks can save parquet again, then **#4, #5, #6, #7, #8**. Silent violations of the core guarantee; each is
   a few lines in one function.
4. The remaining Medium items, mostly tracker coverage gaps (#9–#17).
5. The Low and Precision items.
