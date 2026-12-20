# Rerun-consistency stress suite: findings

This report covers what the end-to-end stress suite in
`flowbook/kernel/tests/stress/` finds on `submission-v3` (base `fb9ff74`).
Code locations refer to that commit.

Each open finding is encoded as an `xfail(strict=True)` test whose `reason=`
states the cause. The suite therefore passes. When a finding is fixed, its
test **XPASSes and fails the run**, which is the signal to remove the marker
and keep the test as a regression test.

The suite was first written against `main` (`7f20bd4`) and found 22 issues.
`submission-v3` fixes 15 of them, and their tests now pass as regression
tests; see the end of this report. The only change made outside the tests is
the removal of the unused `DataFrameProvenance` tracking (see "Provenance
removal" below).

## How the suite works

The existing enforcer unit tests give `ReproducibilityEnforcer.check()`
read and write sets written by the test author. That skips everything that
actually determines them:

- the `TrackingDict` namespace,
- the pandas monkey-patches,
- the class-body rewriter,
- the deep-copy checkpoint, the diff and the alias index,
- the VFS,
- rollback.

The stress harness (`harness.py`) drives a real `flowbook_kernel` subprocess
over ZMQ, one fresh kernel per test from a pre-booted pool. Tests are written
as cell sources only.

The key assertion is an **oracle** for the guarantee in
`REPRODUCIBILITY_PRIMER.md`. `nb.assert_rerun_consistent()` requires that no
cell is stale. It then replays the current sources in a brand-new kernel and
compares each cell's stdout and displayed result, and the final namespace,
with the session.

| File | Area | Tests |
|---|---|---|
| `test_variables.py` | every binding/reading/deleting syntax, globals()/exec, `global`/`nonlocal`, classes, imports, exceptions | 180 |
| `test_predicates_staleness.py` | the 4 predicates, forward/backward staleness, edits, insert/delete/move, continue-after-violation, seeded random walks | 52 |
| `test_mutation_aliasing.py` | 39 container mutation APIs, aliasing, numpy, uncopyable objects, odd `__eq__`/`__deepcopy__` | 126 |
| `test_pandas.py` | every patched pandas entry point (read forms × write forms), column precision, Series, 20 dtypes, file I/O | 404 |
| `test_checkpoint_special.py` | checkpoint reuse, deep-copy caches, DataFrame subsets, `OPT_ACCESSED_VARS_ONLY`, sklearn/scipy, magics, `%diagnostic`, uncopyable-as-write | 31 |

Run with `pytest flowbook/kernel/tests/stress`; it takes about 11 minutes on
4 cores. `FLOWBOOK_STRESS_POOL` sets how many kernels boot in parallel
(default 3). `FLOWBOOK_STRESS_KERNEL_LOG=<dir>` keeps each kernel's log.

On `submission-v3`: **775 passed, 18 xfailed**.

---

## Summary of open findings

| # | Severity | Finding |
|---|---|---|
| 1 | **High** | Rollback deletes variables whose class defines `__deepcopy__` (data loss) |
| 2 | Medium | `df.reset_index(inplace=True)` rerun is accepted and compounds |
| 3 | Medium | `open(path, 'a')` is a write only; append cells compound on rerun |
| 4 | Medium | Class attribute mutation is invisible to the diff and to rollback |
| 5 | Medium | `_`-prefixed user variables are neither tracked, checkpointed nor rolled back |
| 6 | Medium | `%who` (any non-allow-listed introspection magic) is rejected with `HistoryReadError` |
| 7 | Low | Module bindings are not rolled back when a cell *raises* |
| P1 | Precision | `iloc`/`iat` reads conflict with value writes to *other* columns |
| P2 | Precision | `df.shape[0]` conflicts with any in-place column value write |
| P3 | Precision | The `try: x / except NameError: x = …` default idiom is rejected |
| L1–L4 | Limitation | Module attributes, pandas options, global RNG state, `__deepcopy__` returning `self` |

---

## 1. Rollback deletes variables whose class defines `__deepcopy__` (High: data loss)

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
rollback, `s` **no longer exists**.

**Root cause.** `MemoryCheckpoints.restore` (`memory_checkpoint.py:2761`)
first deletes every checkpointable variable from `user_ns` (`:2788`),
including the class `Sticky`, and only then deep-copies the checkpoint
(`:2792`). The user's `__deepcopy__` looks up `Sticky` in its function
globals, which is now the emptied namespace, and raises `NameError`. The
copier treats the object as uncopyable and silently drops `s`.

**Proposed change.** Deep-copy the checkpoint *before* touching the
namespace, then swap:

```python
restored_vars, memo, _ = self._deep_copy_user_ns(cp.user_ns)
for k in to_delete: del user_ns[k]
user_ns.update(restored_vars)
```

Never drop a variable during restore. If a value fails to copy, restore the
checkpoint object itself (the checkpoint is discarded afterwards) and log a
warning.

**Test.** `test_mutation_aliasing.py::TestUnusualObjects::test_object_with_custom_deepcopy`

## 2. `reset_index(inplace=True)` rerun compounds (Medium)

**Repro.** Run `@B df.reset_index(inplace=True)` twice. The second run is
accepted and adds `level_0`; a third run raises.

**Root cause.** The inplace wrapper (`_wrap_inplace_structural`,
`column_tracking.py:1304`) records the row/index/dtype writes. It does not
record the read of the index that `reset_index` turns into a column. The
cell therefore never reads what it writes, and NoReadAndWrite cannot fire.

**Proposed change.** In the wrapper, record an index (`Rows`) structural
read for `reset_index`/`set_index` before calling the original, so the
non-idempotent rerun is rejected as NoReadAndWrite.

**Test.** `test_pandas.py::test_mutation_api_twice_in_a_row[reset_index_inplace]`

## 3. Append-mode `open` is treated as a pure write (Medium)

**Repro.** `@A` writes `'a'` to `log.txt`; `@B` does
`open('log.txt','a').write('b')`. Rerunning @B is accepted and the file
becomes `'abb'`.

**Root cause.** The VFS open hooks classify any of `w x a +` as a write and
record no read (`is_write = any(c in mode for c in "wxa+")`,
`virtual_fs.py:609` and `:981`). Appending, and `r+`, depend on the
existing content.

**Proposed change.** For modes containing `a` or `+`, record a file read
*and* a write, so NoReadAndWrite catches the self-dependency. In overlay
mode, also copy the real file into the overlay before appending.

**Test.** `test_pandas.py::TestFiles::test_append_to_file_is_read_and_write`

## 4. Class attribute mutation is invisible (Medium)

**Repro.** `@A class C: n = 0`, then `@B C.n += 1`. @B is accepted on every
rerun: `C.n` drifts, and rollback cannot undo it.

**Root cause.** Classes are checkpointed by reference, and
`Diff._compare_callable` compares type objects by identity only
(`diff.py:1969`). `_is_user_defined_class` (`memory_checkpoint.py:2269`)
identifies them but does not snapshot their `__dict__`. `submission-v3`
added state diffing for notebook-defined *functions*; classes need the same.

**Proposed change.** For user-defined classes, snapshot the non-callable
entries of `vars(cls)`, each deep-copied. Diff them, and restore them on
rollback with `setattr`.

**Tests.** `test_variables.py::test_class_attribute_*`

## 5. Underscore-prefixed user variables escape everything (Medium)

**Repro.**
- Staleness: `@A _tmp = 1`, `@B y = _tmp`. Edit and rerun @A, and @B is not
  stale.
- Rollback: `@A _buf = [1]`, then `@B _buf.append(2); 1/0`. After the error,
  `_buf == [1, 2]`.

**Root cause.** `is_valid_variable_name` (`memory_checkpoint.py:1174`)
excludes *every* name starting with `_`. The intent is IPython's `_`, `__`,
`_1`, `_i`, `_oh`, etc., which `tracking._is_ipython_result_var` already
recognizes precisely.

**Proposed change.** Exclude only IPython bookkeeping names (reuse
`_is_ipython_result_var`, plus `_ih`/`_oh`/`_dh`/`_exit_code` and FlowBook's
`_flowbook_*`).

**Tests.** `test_variables.py::test_underscore_variable_*`

## 6. `%who` is rejected with `HistoryReadError` (Medium, false positive)

**Repro.** `@A x = 1`, then `@B %who`.

**Observed.** @B fails:

```
HistoryReadError: FlowBook blocked this read of 'In': IPython's numbered
output/input history depends on the order cells were run ...
```

**Root cause.** `submission-v3` now tracks magic-only cells unless every
magic is in `_STATE_FREE_MAGICS` (`flowbook_kernel.py:2078`). `%who`, `%whos`
and `%who_ls` are not in that set. `%who` iterates the user namespace, which
touches `In`, and `TrackingDict._check_blocked` (`tracking.py:234`) raises.
The fix for #14 on `main` (`%time stmt` bypassing enforcement) was right;
this is a side effect of it.

**Proposed change.** Add the namespace-introspection magics (`who`, `whos`,
`who_ls`, `env` without assignment, `ls`, `pwd`) to `_STATE_FREE_MAGICS`. Or
suspend the history-read block while a line magic's own code runs, keeping
it for user expressions.

**Test.** `test_checkpoint_special.py::TestMagics::test_pure_magic_cell_skips_enforcement`

## 7. Imports are not rolled back when a cell raises (Low)

**Repro.** `import math` followed by `import nonexistent_xyz` in one cell.
After the `ModuleNotFoundError`, `math` is still bound, but no cell recorded
writing it.

**Root cause.** The Python-error path (`flowbook_kernel.py:1756`) and the
timeout path (`:1745`) call `_restore_checkpoint` but not
`rollback_module_bindings`. Modules are not checkpointed, and only the
predicate-rejection path undoes them (`:1810`).

**Proposed change.** Call `rollback_module_bindings(user_ns)` on the error
and timeout paths too.

**Test.** `test_variables.py::test_failed_import_rolls_back_and_writes_nothing`

---

## Precision (sound, but rejects reproducible notebooks)

### P1. Positional reads conflict with writes to other columns

`@B r = df.iloc[:, 0]` (also `df.iloc[1, 0]`, `df.iat[0, 0]`), then a later
`@C df['b'] = 0.0` (existing column, values only). @C is rejected as a
"Backward Structural Mutation" because @B "read `df.columns`".

`submission-v3` records a column-set read for positional access, which is
right: positions depend on column order. But a value-only write to an
existing column is a `Col` write, and `Col ▷ Cols` holds. **Proposed:** let
`Col` writes conflict with `Cols` reads only when the column is added or
removed, which is already tracked separately as a `Cols` write, or narrow
`▷` for in-place value writes. Update the ▷ fixture and both
implementations together.

**Test.** `test_pandas.py::test_column_read_is_precise_wrt_other_column_write[iloc_col|iloc_cell|iat]`

### P2. `df.shape[0]` vs. column value writes

`r = df.shape[0]` followed by a later `df['b'] = 0.0` is rejected, although
neither the row count nor the column set changed. `len(df)` and `df.index`
are precise. **Proposed:** treat a `shape` read like `len` plus a column-set
read, so only row or column-set changes conflict with it.

**Test.** `test_pandas.py::test_row_structure_read_unaffected_by_value_write[nrows]`

### P3. `try: x / except NameError: x = 0` is rejected

On its first run, with `x` undefined, the cell is rejected with
NoReadAndWrite plus WriteBeforeRead, because the failed lookup of `x` is now
recorded as a read. A fresh rerun takes the same path, so the cell is
reproducible.

**Proposed:** record a failed lookup as a read only for NoReadBeforeWrite
and staleness. A later writer of `x` really would change the path taken. Do
not count it for NoReadAndWrite or WriteBeforeRead.

**Test.** `test_variables.py::test_try_name_error_default_when_undefined`

---

## Limitations (documented; strict xfails labelled `LIMITATION`)

- **L1. Module attributes** (`math.counter += 1`): modules are never
  checkpointed.
- **L2. pandas global options**: `pd.set_option(...)` in a later cell
  changes earlier cells' printed output without staling them.
- **L3. Global RNG state**: unseeded `random`/`np.random` draws differ
  between the session and a fresh rerun.
- **L4. A `__deepcopy__` that returns `self`**: the checkpoint aliases the
  live object, so the diff sees no change.

---

## Provenance removal (this branch)

`kernel_support/column_provenance.py` recorded, per DataFrame, which cell
first created, deleted or retyped each column. On `main` it lived in
`df.attrs`, which:

- broke `to_parquet`, because pandas JSON-encodes attrs;
- made `concat`/`merge` and pyarrow drop the user's own attrs;
- was deep-copied on almost every pandas operation.

`submission-v3` moved it to a side table (AUDIT-19), but nothing ever reads
it. It is left over from `_inject_structural_writes()`, which the enforcer
replaced with operation-time `TrackingData`. The "reporting" use it was kept
for was never built, and no kernel message or frontend code reads it.

This branch deletes it:
- removed the module and its tests;
- removed the `record_*` calls, each of which sat beside the `TrackingData`
  call the enforcer uses;
- renamed `_wrap_inplace_for_provenance` to `_wrap_inplace_structural`;
- updated `FORMAL_DEVELOPMENT.md` §12 and `CONFLICT_RELATION.md`.

`test_pandas.py::TestFiles::test_tracking_leaves_attrs_alone` checks that
tracking adds nothing to `df.attrs`, and that `concat` and parquet preserve
user attrs.

---

## Fixed on `submission-v3` (found on `main`; now regression tests)

| Finding on `main` | Regression test(s) |
|---|---|
| Non-string column labels (ints, MultiIndex, `df.T`) wedged the kernel: no `execute_reply` | `test_pandas.py::test_special_dtype_*[int_column_labels\|multiindex_cols]`, `test_derived_frame_mutation_does_not_touch_input[df2 = df.T]` |
| `to_parquet` raised (`DataFrameProvenance` in `attrs`) | `TestFiles::test_parquet_roundtrip`, `TestFiles::test_tracking_leaves_attrs_alone` |
| `to_parquet(path)` rejected as reading its own output (`isdir` probe) | `TestFiles::test_parquet_roundtrip` |
| WriteBeforeRead "ambient" exemption accepted reads of names only an edited/deleted cell wrote | `TestWriteBeforeRead::test_edit_away_own_definition_then_read_it`, `::test_delete_only_writer_then_rerun_reader` |
| Rejected rerun of an edited cell cleared its staleness | `TestEdits::test_rejected_rerun_keeps_cell_stale` |
| Swapping two writers of the same name staled nothing | `TestStructure::test_swap_two_writers_of_same_name` |
| Large primitive list: mutation after a rolled-back mutation went undetected | `TestCheckpointReuse::test_mutation_after_rolled_back_mutation[1000]`, `::test_repeated_rejections_do_not_corrupt_reused_copy` |
| Adding a column above `sum`/`mean`/`isna`/`repr`/`concat`/`merge` staled nothing | `test_added_column_inserted_above_whole_frame_reader[*]` |
| `merge` recorded only its `on` columns | `test_whole_frame_read_conflicts_with_any_column_write[merge]`, `test_column_write_inserted_above_whole_frame_reader[merge]` |
| `.at`/`.iat` were not column reads | `test_column_read_conflicts_with_later_column_write[at\|iat]`, `test_column_write_inserted_above_column_reader[at\|iat]` |
| NoReadBeforeWrite ignored File locations | `TestFiles::test_file_read_before_later_writer` |
| `%time <stmt>` bypassed enforcement | `TestMagics::test_timing_magic_still_enforced[line_time]` |
| Function hidden state (mutable defaults, closures) was not diffed | `TestAliasing::test_mutation_of_function_default_argument`, `::test_closure_cell_mutation` |
| `'x' in globals()` was not a read | `test_variables.py::test_membership_test_on_globals_is_a_read` |
| Key-order-only dict/`OrderedDict` changes were invisible | `test_in_place_mutation_rejected_and_rolled_back[ordered_dict_move]`, `TestUnusualObjects::test_dict_order_change_is_mutation` |

Four tests were adjusted to `submission-v3`'s intended behaviour:

- Moving a reader above its writer is now reported as WriteBeforeRead, not
  NoReadBeforeWrite. Both are correct, and the tests accept either.
- The positional-read precision cases (P1) and the failed-lookup idiom (P3)
  became strict xfails.

## Suggested order of work

1. **#1**: data loss on rollback.
2. **#6**: a common magic now errors.
3. **#2, #3, #4, #5**: silent violations of the rerun guarantee.
4. **#7** and the precision items.
