# Rerun-consistency stress suite: findings

This report covers what the end-to-end stress suite in
`flowbook/kernel/tests/stress/` finds on `submission-v3` (base `7ed4e5a`).
Code locations refer to that commit.

Each open finding is encoded as an `xfail(strict=True)` test whose `reason=`
states the cause. The suite therefore passes. When a finding is fixed, its
test **XPASSes and fails the run**, which is the signal to remove the marker
and keep the test as a regression test.

The suite was first written against `main` (`7f20bd4`) and found 22 issues.
`submission-v3` fixes 16 of them, and their tests now pass as regression
tests; see the end of this report. Outside the tests, this branch removes the
unused `DataFrameProvenance` tracking (see "Provenance removal" below). It
also fixes findings #1–#6 and P3, one commit each (see "Fixed on this
branch").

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

On this branch: **791 passed, 8 xfailed**.

---

## Summary of open findings

| # | Severity | Finding |
|---|---|---|
| P1 | Precision | `iloc`/`iat` reads conflict with value writes to *other* columns |
| P2 | Precision | `df.shape[0]` conflicts with any in-place column value write |
| L1–L4 | Limitation | Module attributes, pandas options, global RNG state, `__deepcopy__` returning `self` |

---

---

## Precision (sound, but rejects reproducible notebooks)

### P1. Positional reads conflict with writes to other columns

`@B r = df.iloc[:, 0]` (also `df.iloc[1, 0]`, `df.iat[0, 0]`), then a later
`@C df['b'] = 0.0` (existing column, values only). @C is rejected as a
"Backward Structural Mutation" because @B "read `df.columns`".

`submission-v3` records a column-set read for positional access, which is
right: positions depend on column order. But a value-only write to an
existing column is a `Col` write, and `Col ▷ Cols` holds.

**Why this is not fixed yet: the obvious fix is unsound.** The original
proposal was to drop `Col ▷ Cols` and record `Cols(d)` only for writes that
add or delete a column. That needs three more changes: drop `Cols ▷ Col` as
well, have tracked dtype changes also write `Col(d, c)`, and narrow ▷▷
(otherwise every column-adding cell stales every later one through
`Cols ▷▷ Cols`). All of that was tried on this branch and reverted, because
"adds a column" was decided from the *live* frame:

- `@A df = ...`, `@C df['d'] = 0`. Run @A and @C, then run @C again: `d`
  exists, so the rerun is a value-only write and `W_C` loses `Cols(df)`.
- Insert `@B n = len(df.columns)` between them. @B sees `d`; a top-down run
  would not. Today @B is rejected (NoReadAboveWrite via `Col ▷ Cols`); under
  the fix it would be accepted.

A sound fix has to decide whether a `Col(d, c)` write adds `c` *in a
top-down run*. It would use the columns `d` had when the cell above created
it (`NotebookState.frame_columns`, as `_uncovered_column_reads` does for
reads) and the `Col` writes in between. It also has to re-decide this
whenever a stored `W_j` is used, because editing the creating cell changes
the answer. That makes ▷ context-dependent in NoReadAboveWrite,
NoWriteBelowRead and both staleness rules, so it is a design change rather
than a matrix edit. `test_column_set_read_above_rerun_column_adder_is_rejected`
pins the counterexample for whoever takes it on.

**Test.** `test_pandas.py::test_column_read_is_precise_wrt_other_column_write[iloc_col|iloc_cell|iat]`

### P2. `df.shape[0]` vs. column value writes

`r = df.shape[0]` followed by a later `df['b'] = 0.0` is rejected, although
neither the row count nor the column set changed. `len(df)` and `df.index`
are precise. `df.shape` already records only `Cols(df)` and `Rows(df)`, so
this is P1 again (`Col ▷ Cols`). It is fixed by the same top-down change and
is blocked on it.

**Test.** `test_pandas.py::test_row_structure_read_unaffected_by_value_write[nrows]`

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

## Fixed on this branch

| # | Finding | Fix | Test(s) |
|---|---|---|---|
| 1 | Rollback deleted variables whose class defines `__deepcopy__` | `MemoryCheckpoints.restore` deep-copies the checkpoint before clearing the namespace, so a user `__deepcopy__` can still look up its class | `TestUnusualObjects::test_object_with_custom_deepcopy`, `test_memory_checkpoint.py::test_restore_object_whose_deepcopy_reads_the_namespace` |
| 2 | `open(path, 'a')` was a write only; append cells compounded on rerun | Opens that keep the contents (`a`, `a+`, `r+`, `O_APPEND`, `O_RDWR` without `O_TRUNC`) record a read before the write; full overlay mode seeds the overlay with the real contents. `logging` opens stay pure writes | `TestFiles::test_append_to_file_is_read_and_write`, `test_virtual_fs.py::TestContentPreservingOpens` |
| 3 | Class attribute mutation was invisible to the diff and to rollback | The checkpoint snapshots the data attributes of notebook classes (`_snapshot_class_state`); the diff compares them and restore puts them back on the same class object | `test_variables.py::test_class_attribute_*`, `test_memory_checkpoint.py::TestNotebookClassState`, `test_conformance_realkernel.py::test_class_attribute_mutation` (was a strict xfail) |
| 4 | Underscore-prefixed user variables were never tracked, checkpointed or rolled back | `is_valid_variable_name` excludes only IPython bookkeeping names (`_`, `__`, `___`, `_N`, `_i`, `_ii`, `_iii`, `_iN`, `_ih`/`_oh`/`_dh`, `_exit_code`), dunders and `_flowbook*`; other `_name`s are ordinary variables | `test_variables.py::test_underscore_variable_*`, `test_memory_checkpoint_edge_cases.py::test_underscore_user_variables_are_valid`, `test_column_tracking.py::test_underscore_user_variable_is_walked` |
| 5 | `%who` (and other inspector magics) was rejected with `HistoryReadError` | `TrackingDict._check_blocked` blocks history reads (`In`, `Out`, `_3`, ...) only when the lookup comes from the cell's own code, not from IPython's (`_read_by_ipython`); the magic still reads the variables it lists | `TestMagics::test_who_magic_runs_and_reads_the_variables_it_lists`, `test_tracking.py::TestHistoryReadBlock` |
| 6 | Imports were not rolled back when a cell raised | The error and timeout paths call `rollback_module_bindings` before restoring the checkpoint, as the rejection path already did | `test_variables.py::test_failed_import_rolls_back_and_writes_nothing`, `test_failed_cell_restores_rebound_module` |
| P3 | The `try: x / except NameError: x = 0` default idiom was rejected (NoReadAndWrite + WriteBeforeRead) | `absent_reads` now covers names looked up while unbound before the cell bound them; NoReadAndWrite does not pair such a `Var(x)` read with the cell's own write, and WriteAboveRead already exempts it. It still counts for NoReadAboveWrite and staleness. A second run reads the bound `x` and is rejected | `test_variables.py::test_try_name_error_default_*`, `test_absent_lookup_then_binding_with_read_of_value_is_rejected_on_rerun`, `test_tracking.py::TestAbsentReads` |
| (4) | Found while fixing #4: checkpointing a variable bound to a function with unresolvable annotations (`reader = pd.read_csv`) crashed with `NameError` in `get_type_model`. Underscore names made the CSV-downsample patch hit it | `get_type_model` describes such a function without annotations | `TestUnusualObjects::test_function_with_unresolvable_annotations`, `test_extended_types_coverage.py::TestUnresolvableAnnotations`, `test_downsample_csv.py::TestDownsampleCSVKernel::test_patch_works_in_kernel` |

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
| `df.reset_index(inplace=True)` rerun was accepted and compounded |  `test_mutation_api_twice_in_a_row[reset_index_inplace]` |
| `%time <stmt>` bypassed enforcement | `TestMagics::test_timing_magic_still_enforced[line_time]` |
| Function hidden state (mutable defaults, closures) was not diffed | `TestAliasing::test_mutation_of_function_default_argument`, `::test_closure_cell_mutation` |
| `'x' in globals()` was not a read | `test_variables.py::test_membership_test_on_globals_is_a_read` |
| Key-order-only dict/`OrderedDict` changes were invisible | `test_in_place_mutation_rejected_and_rolled_back[ordered_dict_move]`, `TestUnusualObjects::test_dict_order_change_is_mutation` |

Four tests were adjusted to `submission-v3`'s intended behaviour:

- Moving a reader above its writer is now reported as WriteBeforeRead, not
  NoReadBeforeWrite. Both are correct, and the tests accept either.
- The positional-read precision cases (P1) and the failed-lookup idiom (P3)
  became strict xfails.

## Remaining work

1. **P1/P2**: needs the top-down "does this write add a column?" decision
   described under P1. It is a design change to how stored write sets meet
   ▷, not a matrix edit.
2. **L1–L4**: documented limitations, outside the namespace model.
