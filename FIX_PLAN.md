# Plan: fixing the issues in `AUDIT_REPORT.md`

This plan covers every issue ID in the report: AUDIT-1–24, T1–T10, F1–F5, P1, D1–D9, FD-1–10, FC-1–11 and CR-1–8.
Duplicates are folded in: T11 = AUDIT-19, T12 = AUDIT-9. It is a plan only. No product code has been changed.

## Ground rules

- **Branch.** Do the work on a new branch, `audit-fixes`, cut from `submission-v3`. Merge the `paper-audit` tests
  into it first. Land one phase at a time, one commit (or PR) per issue.
- **Tests come first, and already exist.** Every bug has a strict-xfail (Python) or `it.failing` (Jest)
  regression test on `paper-audit`. A fix is done when its test XPASSes and the marker is removed in the same
  commit. Strict xfail makes forgetting this a failure.
- **Existing tests that encode the current behavior** must be updated deliberately in the same commit, with the
  reason in the commit message, never deleted silently. Expected hot spots:
  - about 47 test files mention moves (AUDIT-1);
  - 20 files contain `.loc`/`.iloc` writes (AUDIT-4);
  - `ambient` WriteBeforeRead tests (AUDIT-2);
  - `infer_dtype` conversion tests (AUDIT-16/17);
  - one VFS scope test (AUDIT-7);
  - the provenance tests (AUDIT-19).
- **Spec sync.** Per `CLAUDE.md`, every phase updates `FORMAL_DEVELOPMENT.md` (and `CONFLICT_RELATION.md` where
  relevant) in the same commit. Phase 6 is the cleanup pass, not the first time the docs are touched.
- **Measure impact.** After Phases 1, 3 and 4, rerun the real-kernel suites. After Phase 3, rerun FlowBookEval
  step A, because those fixes can change which cells get flagged (see Phase 7).

Size key: **S** < ½ day · **M** ½–2 days · **L** > 2 days.

---

## Phase 0 — Infrastructure (do first; everything else depends on it)

| Item | Change                                                                                                                                                                                                                                                                                                                                      | Size |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| D5   | CI: run the full `pytest flowbook -n auto`, the real-kernel suites (`test_conformance_realkernel.py`, `test_paper_audit_*.py`) and `jlpm test` on every push. Today only `test_litmus.py` and `test_paper_examples.py` run.                                                                                                                 | S    |
| D6   | Pin `mcp>=1.x,<2` in `pyproject.toml` (or port to the 2.x API).                                                                                                                                                                                                                                                                             | S    |
| D7   | Move timing-sensitive tests (`test_cudf_checkpoint_inflation.py`, the MCP truncation/paging test) to a separate, non-blocking `perf` CI job; they remain tests, run serially. Make the timing file per-process (`flowbook-times.<pid>.json`), or write it only when `FLOWBOOK_TIMINGS_FILE` is set, so concurrent kernels can't corrupt it. | S    |
| D4   | Add a `Session` option for a graceful shutdown (`shutdown_kernel(now=False)`) and make `assert_output_consistent` run the fresh notebook in `s.order`, not dict order. Port the paper-figure tests in `test_paper_examples.py` to the real-kernel `Session` harness, so they stop relying on hand-written tracking.                         | M    |

**Status: done** (branch `audit-fixes`).

- D5: the `test` job runs `pytest flowbook -n auto -m "not serial"` and then `-m serial`; the lint job runs
  `jlpm test`; `workflow_dispatch` added. Locally: 4538 passed, 77 xfailed; serial: 5 passed.
- D6: `mcp>=1.2,<2`; later ported to the 2.x API (`MCPServer`), extra now `mcp>=2,<3`.
- D7: a `serial` pytest marker instead of a separate job (the two memory/load-sensitive classes). The
  timings file stays shared, but each write is a locked read-merge-write (`fcntl.flock`), so concurrent
  kernels keep valid JSON and every entry (`flowbook/util/tests/test_timings_file.py`).
- D4: `Session.close(graceful=True)`, `Session.set_order`, document-order fresh runs, a retry on the
  kernel-port race under xdist, and `test_paper_examples_realkernel.py` (Figs. 1–4 on a real kernel).
  Porting found AUDIT-25 (step 1.13).

## Phase 1 — Core analysis: make the enforcer match the verified model

These are small, local changes in `reproducibility_enforcer.py` / `notebook_state.py` with fast unit tests
(`test_paper_audit_unit.py`). Order matters: AUDIT-9 and AUDIT-10 first (no behavior risk), then the shared
"covers" helper, which three fixes need.

| #    | Issue               | Change                                                                                                                                                                                                                                                                                                                                                                                                                                       | Size |
| ---- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| 1.1  | AUDIT-9             | `snapshot_cell_state` stores a **copy**: `CellStatus(is_clean, set(reasons))` plus the fingerprint. Restore re-installs the copy.                                                                                                                                                                                                                                                                                                            | S    |
| 1.2  | AUDIT-10            | After a rejection plus rollback, send `self._enforcer.get_stale_cells()` as `stale_cells` (`flowbook_kernel.py:2051-2066`), never the empty result list.                                                                                                                                                                                                                                                                                     | S    |
| 1.3  | AUDIT-5, FC-11      | `_check_forward_contamination` / `_writes_of`: use stored `W_j` **∪** diff-derived writes, never the diff alone.                                                                                                                                                                                                                                                                                                                             | S    |
| 1.4  | —                   | New helper in `locations.py`: `write_covers(w, r)`. It holds when `w` conflicts with `r` under ▷, **or** `w = Var(x)` and `r` is a `Col`/`Cols`/`Rows` location whose qualifier is the object `x` was bound to (match by `loc_id`, falling back to `var_name`). Same thing for writes: `write_covers_write`. Unit-test it against the matrices. Mirror it in TS only if the frontend needs it (it does not today).                           | S    |
| 1.5  | AUDIT-3, FC-2, CR-7 | Dropped-write BackwardStale: find LastWriter with `write_covers_write`. This is what the spec already describes (`last_writer_for`, variable level). Make `_handle_deletions` and the rerun path share one function, so delete and rerun can't drift apart again.                                                                                                                                                                            | M    |
| 1.6  | AUDIT-2, FC-3, FD-3 | WriteAboveRead over **typed** locations: every `r ∈ R_i` must be covered by some `W_j`, `j < i` (use 1.4, so a `Col` read is covered by the `Var` write that created the frame). Replace the "present in namespace" exemption with an explicit **ambient set**: names in the user namespace right after kernel startup (IPython's `In`, `Out`, `get_ipython`, `exit`, startup-file names), plus anything added via `%flowbook_ambient name`. | M    |
| 1.7  | AUDIT-1, FC-1       | MOVE = DELETE then INSERT. In `set_cell_order`, compute the moved set as the cells not in the longest common subsequence of old and new orders. For each moved cell, run the shared delete routine (1.5), then insert it as a fresh STALE cell with `R = W = ∅`. Delete `_handle_moves`'s crossed-cell heuristic. A more precise move rule is possible later, but only with a proof.                                                         | M    |
| 1.8  | AUDIT-12, FD-2      | NoWriteBelowRead: check against **all** earlier executed cells, not only clean ones (`_check_backward_mutation_new`, `:1779-1783`). This matches supplement Def. 2.2 and Lean. _(Decision D-A below.)_                                                                                                                                                                                                                                       | S    |
| 1.9  | AUDIT-21            | `_execute_without_enforcer`: call the same staleness routine as `check()` (forward **and** backward), not a forward-only copy.                                                                                                                                                                                                                                                                                                               | S    |
| 1.10 | AUDIT-20            | On **every** execute, compare the stored AST fingerprint with the source being executed. If they differ, apply `[Inst-Edit]` before running. On the error path, mark the cell STALE. This also makes F1–F3 and non-FlowBook clients harmless to soundness.                                                                                                                                                                                   | M    |
| 1.11 | AUDIT-6             | Executions without a `cell_id` (console, debugger, variable inspector): treat them as an anonymous cell **above** all cells. Run the checks, and mark every cell whose `R`/`W` conflicts with its writes STALE; record no `R`/`W` for it. Read-only evaluations (inspector) then cost nothing.                                                                                                                                               | M    |
| 1.12 | AUDIT-24            | Make `continue_after_violation` leave an accepted violating cell **STALE**, with reason `ACCEPTED_VIOLATION`, instead of CLEAN. Fix the docstring, which says enabled is the default when the default is off. Log a notice when a cell absent from the order is recorded without checks.                                                                                                                                                     | S    |
| 1.13 | AUDIT-25            | When a cell raises `NameError` for a name that no cell writes, send a `write_before_read` violation naming it (Fig. 3.2). The cell stays STALE as today.                                                                                                                                                                                                                                                                                     | S    |

**Exit criteria.**

- All AUDIT-1/2/3/5/6/9/10/12/20/21 tests pass.
- `test_conformance_realkernel.py` and the paper-example suites stay green; tests deliberately updated per the
  ground rules are listed.

**Status: done** (branch `audit-fixes`). Notes on what landed:

- 1.4 is `write_covers_read` / `write_covers_write` in `locations.py`; a frame matches by `LocRef` name **or**
  stable id (over-approximating a last writer only marks more cells stale).
- 1.5: dropped writes are computed on the **tracked** part of `Wᵢ` only (Var/Col/structural/File). Diff-derived
  locs depend on the incoming store (re-adding an existing column changes no `Cols(d)`), so their absence on a
  rerun is not a dropped write.
- 1.6: the ambient set is "names present before the first execution" (kernel startup, IPython names), captured by
  the kernel and, without a kernel, from the first `check()`'s pre-checkpoint, plus `add_ambient()`. Column reads
  are checked against `NotebookState.frame_columns` (the columns a `Var(x)` rebinding produced). A read written only
  by a cell **below** is reported once, as NoReadBeforeWrite (Fig. 3.3), not also as WriteAboveRead.
- 1.7: the moved set is a maximum-weight common subsequence complement, weighted to keep executed clean cells in
  place (any common subsequence is a valid delete + insert decomposition). `_handle_moves` is gone.
- 1.10/1.12/1.13 add two reason types, `execution_error` and `accepted_violation` (Python, TS, parity fixture).
- 1.11: id-less executions run `check_anonymous()`.
- AUDIT-22's soundness test passes after 1.7 (the order-sync work in 5.6 remains).
- Existing tests updated on purpose (old rules): the move tests and four litmus cases (moved cell is now stale),
  five forward-dependency / two `TestBackwardConflictFreshOnly` tests (NoWriteBelowRead now checks stale cells),
  one continue-mode test (accepted cell is now STALE), two unit fixtures that read a never-written `y` (declared
  ambient), two column tests that claimed a column assignment rebinds `df`, and one MCP shared-kernel test whose
  second session read `x` with no writer in its own cell order.
- The real-kernel harness now uses IPC transport: TCP port races under xdist hung a worker in a zmq send.

## Phase 2 — Checkpoint, diff and rollback fidelity

| #   | Issue               | Change                                                                                                                                                                                                                                                                                                                        | Size |
| --- | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| 2.1 | AUDIT-16            | **Never mutate the live object.** Remove `df[col] = converted` on the original (`deepcopy.py:1660-1670`). Convert only inside the copy, or drop the object-to-specialized conversion entirely. With `infer_string` on, its main string use is moot.                                                                           | S    |
| 2.2 | AUDIT-17            | Follows from 2.1: compare the copy against the original's actual dtype, so reading an object Series is no longer reported as a mutation, and rollback no longer changes dtypes.                                                                                                                                               | S    |
| 2.3 | AUDIT-13, T10       | Use a strict diff (`Diff(strict=True)`):<br>• type-exact scalars (`1` vs `1.0` vs `np.int64`) and bitwise float equality, so `-0.0` differs from `0.0`;<br>• dict key **order**;<br>• DataFrame `index.name`, `columns.name`, index dtype and `attrs`.<br>Map index/columns metadata changes to `Rows(d)` / `Cols(d)` writes. | M    |
| 2.4 | AUDIT-14            | Alias index (`memory_checkpoint.py:1254-1265`): follow `__self__`, `__func__`, `partial.func/.args/.keywords`, and `functools.cached_property` holders.                                                                                                                                                                       | S    |
| 2.5 | AUDIT-18            | Run the recoverability classification **before** `_check_for_truncation`. Skip the truncation error for variables in `tracking.writes` (a rebinding needs no detail).                                                                                                                                                         | S    |
| 2.6 | AUDIT-11, AUDIT-15  | Restore only the keys the checkpoint holds: leave uncopyable bindings (generators, handles) alone, and don't rebind variables that did not change. Preserve numpy view aliasing by copying `.base` once in the memo and re-slicing.                                                                                           | M    |
| 2.7 | AUDIT-19, T11, FC-9 | Move `DataFrameProvenance` out of `df.attrs` into a `weakref.WeakKeyDictionary` side table keyed by the frame. Fix the docs that call it harmless.                                                                                                                                                                            | M    |

**Status: done** (branch `audit-fixes`). Notes on what landed:

- 2.1/2.2: `_convert_object_dtypes` is off; the optional conversion (when re-enabled) touches only the copy. This
  exposed a rollback bug: `infer_dtype` calls `[1, 'a', [1, 2]]` "mixed-integer", which was on the
  immutable fast path, so the copy shared the list. "mixed-integer" now takes the element-wise check
  (the Series diff keeps it on its own fast path, `_DIFF_FAST_KINDS`).
- 2.3 is a new `Diff(exact=True)` mode used by `MemoryCheckpoint.diff` (the generic `strict` flag is unchanged).
  Index name/dtype maps to `Rows(d)` (`_structural_index`); `columns.name` and `attrs` map to `Cols(d)` via a new
  `FrameMetadataChanged` change. This also fixes T10 (`test_dataframe_metadata_mutation_detected`).
- 2.4: `_callable_referents` (bound methods, builtin bound methods, partials). Builtin bound methods were copied
  as atomic (the copy stayed bound to the live object); `_deepcopy_builtin` rebinds them to the copied owner.
- 2.6: `restore` keeps a binding that could not be copied at save time while it still holds the same object
  (`MemoryCheckpoint._uncopied_ids`). Numpy views of an array already copied in the same pass are re-created as
  views of the copy (`_rebase_view`). Not done: "don't rebind unchanged variables" (object identity still changes
  on rollback); a view whose base is not itself a namespace value is still copied independently.
- 2.7: the side table is `id(df)` → (weakref, store), since DataFrames are unhashable. Nothing on the conflict
  path read provenance, so copies now simply start without it.
- Existing tests updated on purpose: three object-conversion tests, two provenance copy tests (copies no longer
  carry provenance), the bound-method alias-walk test, and the immutable-kinds test.
- Overhead benchmark not rerun here (needs FlowBookEval's cluster harness); see Phase 7.

**Exit criteria.** `test_paper_audit_checkpoint.py` passes, and the checkpoint/diff test suites stay green.
Check that checkpoint overhead does not regress, using the overhead benchmark (`exp/overhead-ab` in FlowBookEval
or `flowbook_compare_overhead` on a few notebooks).

## Phase 3 — Read/write tracking (largest precision/recall impact)

| #    | Issue          | Change                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Size |
| ---- | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| 3.1  | T1, FC-7, CR-8 | **Conservative default for DataFrame reads.** If a cell reads frame `d` through any access whose columns are not all attributed, record `Cols(d)` plus `Col(d,c)` for every current column. "Not all attributed" covers a derived frame, a boolean mask, a method not on an explicit "reads only these columns" list, or an in-cell alias. Then, as a precision step, link derived frames to their source (a weak map from derived id to source id and column mapping) so common pipelines get exact column reads back. | L    |
| 3.2  | T2, CR-2       | Whole-frame readers (`repr`/`print`/`display`, `info`, `describe`, reductions, `iloc[row]`) also record `Cols(d)`. Rewrite CR-2 in `CONFLICT_RELATION.md` as a known gap that this closes.                                                                                                                                                                                                                                                                                                                              | S    |
| 3.3  | AUDIT-4, FC-8  | Element-wise updates (`loc`/`iloc`/`at`/`iat` setitem with a row selector, `mask`/`where(inplace)`, `update`): record them as a **read and a write** of the column. That makes them NO*READ_AND_WRITE when the column comes from an earlier cell, which is the paper's Fig. 5b rule, and leaves them allowed on a frame the cell itself created. *(Decision D-B.)\_                                                                                                                                                     | M    |
| 3.4  | T3             | Stop spurious column reads:<br>• `eval`/`query`: parse the expression (`pandas.core.computation.expr`) and record only the names it uses;<br>• `df.a = v` on an existing column label: a pure column write;<br>• `apply(axis=1)`: keep recording all columns (documented over-approximation); this resolves the recorded eval FP `wlyp` and possibly `mpfv`.                                                                                                                                                            | M    |
| 3.5  | T4             | In `TrackingDict.__getitem__`, `get`, `__contains__` and `keys()`-based membership: record `Var(x)` **before** the lookup, so an absent name is still a read.                                                                                                                                                                                                                                                                                                                                                           | S    |
| 3.6  | T5             | Treat reads of `_`, `__`, `___`, `_N` and `Out[N]` as reads of a pseudo-location `Out(cell)` written by the producing cell. If that is too fiddly, block them like uncopyable reads, with a clear message.                                                                                                                                                                                                                                                                                                              | M    |
| 3.7  | T6             | During tracked execution, route the user module's `__dict__` through the tracked mapping (a module subclass with `__getattr__`/`__setattr__`), so `__main__.x` and `sys.modules['__main__']` reads and writes are recorded.                                                                                                                                                                                                                                                                                             | M    |
| 3.8  | T7             | Keep tracking enabled during `var_expand`, filtering only FlowBook's own frame copy, so `{x}` and `$x` in magic arguments are reads.                                                                                                                                                                                                                                                                                                                                                                                    | S    |
| 3.9  | T8             | Split `_STATE_FREE_MAGICS`:<br>• inspectors (`%who`, `%whos`, `%pinfo`, `%psource`, `%pdef`) read their argument, or every user variable;<br>• configuration magics (`%precision`, `%config`, `%autocall`, `%xmode`, `%matplotlib`, `%load_ext`, `%autoreload`) write a pseudo-location `Config` that **every** cell reads.<br>Only magics that are truly state-free stay on the list.                                                                                                                                  | M    |
| 3.10 | T9             | `%%bash`/`%%sh`/`%%script`/`%%system`: show the same "outside guarantees" warning as `!`, and conservatively record a write to `File(*)` (conflicts with every file read).                                                                                                                                                                                                                                                                                                                                              | S    |
| 3.11 | AUDIT-8        | Do not record `exists`/`stat`/`isdir` probes as content reads of a path the **same cell** later writes, or model existence separately (`FileExists(p)`).                                                                                                                                                                                                                                                                                                                                                                | S    |
| 3.12 | CR-3           | Record `rename(columns=…, inplace=True)` as `Cols(d)` (plus `Col` writes for the renamed labels), not `Rows(d)`. Whether it is still rejected as an invalid in-place mutation follows the paper's in-place rule.                                                                                                                                                                                                                                                                                                        | S    |
| 3.13 | (eval FPs)     | FlowBookEval's recorded "read after the cell's own write" false positives (`tltm`, `deds`, `vygp`, `shie`, `hbvx`): a read of a column/structure the same cell already wrote must not count as read-before-write. Find the tracker path (`head()`/`to_csv`/`apply` after the write) and fix it.                                                                                                                                                                                                                         | M    |
| 3.14 | minor          | `_process_diagnostic_magic` (`flowbook_kernel.py:1794`): match `%diagnostic` as a whole token, not as a prefix of `%diagnostics…`.                                                                                                                                                                                                                                                                                                                                                                                      | S    |

**Status: done** (branch `audit-fixes`). Notes on what landed:

- 3.1: derived frames are linked to their sources through `NDFrame.__finalize__` (`record_derivation`); a column
  read on a derived frame maps to the source column, any other read to every source column plus `Cols`. A
  `loc`/`iloc` getitem without a column part reads every column. In-cell aliases share the object key already.
- 3.2: the whole-frame method list now includes `repr`, the `_repr_*_` hooks, every `to_*` writer, `info`,
  `items`, `equals`, `compare`, `dot`, `memory_usage`, `value_counts`; these and `values`/`concat` record
  `Cols(d)` too (`record_whole_read`).
- 3.3: `loc`/`iloc`/`at`/`iat` setitem with a row selector other than `:` reads the column before writing it.
  `mask`/`where(inplace)` and `update` already went through the whole-frame path.
- 3.4: `query`/`eval` parse the expression (Python `ast`, with `@local` and backtick names) and read only the
  names that are columns. `df.c = v` suspends tracking for pandas' internal lookup. `apply(axis=1)` with an
  analyzable lambda/def (`row['c']`, `row.c` only) reads exactly those columns, so it is not always the whole
  frame as planned.
- 3.5: absent-name reads are recorded as `absent_reads`; they are excluded from WriteAboveRead (an absent name
  is not an undefined read) but conflict with a later writer like any `Var` read.
- 3.6: `_`, `__`, `___` are tracked as variables written by the displayhook (`_patch_displayhook`). `_N`, `_iN`,
  `_ih`, `_oh`, `In`, `Out` raise `HistoryReadError` in user code (the "block" fallback of the plan).
- 3.7: `install_main_module_tracking` swaps the user module's class for `_TrackedMainModule`, routing attribute
  reads/writes/deletes through the TrackingDict.
- 3.8: after expansion (still suspended), reads are recorded for the `$name`/`{expr}` names only.
- 3.9: inspectors are tracked code now; configuration magics write `Var('%name')` and every cell reads all such
  locations (`_config_locations`). `%matplotlib inline` / bare `%matplotlib` write nothing (the default).
- 3.10: `%%bash`/`%%sh`/`%%script`/`%%system` add the `!` warning and a `File(*)` write; ▷ and ▷▷ treat `*` as
  matching every path (Python and TypeScript, parity fixture extended).
- 3.11: only directory probes (`os.path.isdir`, including the `os.stat` it makes) of a path the same cell then
  writes are dropped. `exists`/`isfile`/`stat` stay content reads, so the caching idiom
  (`if not exists(p): write(p)`) is still NoReadAndWrite, as its existing tests require.
- 3.12: found a second cause: the `DataFrame._set_axis` patch treated BlockManager axis 0 as the index; it is
  the columns. `df.columns = …` was a Rows write and `df.index = …` went unrecorded. Both fixed; the column-set
  change is `Cols(d)` plus `Col` for removed and added labels. Tracked column deletions now count as recorded
  writes in RecoverableMutation, so `rename(columns=…, inplace=True)` and `del df['b']` on an earlier cell's frame
  are accepted (every change is a recorded write). `drop(columns=…, inplace=True)` still reads the dropped
  column and stays NoReadAndWrite.
- 3.13: a `Cols(d)` read after the cell's own column write of `d` (directly, or through a frame derived from
  `d`) is not recorded; cross-cutting attributes keep their `Rows(d)` part. Covers `head()`, `print`, `to_csv`,
  `isnull()`, `shape` and row-wise `apply` after a write (hbvx). A column-set read before the write is still a
  conflict.
- 3.14: `%diagnostic` must be followed by whitespace or the end of the line.
- Also fixed: `ReproducibilityEnforcer.check` rebuilt `TrackingData` from an explicit field list and silently
  dropped fields added later (`absent_reads`, `column_set_writes`); it now uses `model_copy`.
- Existing tests updated on purpose: `drop_duplicates()` without subset reads every column; `query` reads only
  the expression's columns; `%who` is tracked; `{x}` expansion records a read of `x`.
- Not done: the FlowBookEval step-A rerun (Phase 7, excluded).

**Exit criteria.**

- `test_paper_audit_tracking.py` and the AUDIT-4/8 tests pass.
- Rerun FlowBookEval step A (Phase 7) before merging: 3.1–3.3 add flags and 3.4/3.13 remove them, and the net
  effect on the paper's 203 flagged cells must be known.

## Phase 4 — Files and the virtual filesystem

| #   | Issue   | Change                                                                                                                                                                                                                                                                                                                                                     | Size |
| --- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| 4.1 | AUDIT-7 | Split the two scopes in `virtual_fs.py`:<br>• `_should_track_path`: widen to all paths except an exclude list (Python prefix and site-packages, `~/.cache`, `~/.config`, `/proc`, `/sys`, `/dev`, the Jupyter runtime directory, FlowBook's temp directories). _(Decision D-D on `/tmp`.)_<br>• `_should_overlay`: keep limited to the notebook directory. | M    |
| 4.2 | AUDIT-7 | Wrap native I/O entry points: `pyarrow.parquet.read_table`/`write_table`, `pyarrow.feather`, `pandas.read_parquet`/`to_parquet`/`read_feather`/`to_feather`, `numpy.load`/`save`/`savez`, and `h5py.File`. Record `File(p)` reads/writes, and route writes under the notebook directory through the overlay so rollback covers them.                       | M    |
| 4.3 | D8      | Default to **tracking-only** mode, or keep full VFS but show a one-time visible notice that file writes are held until `%commit_files`. Document the semantics either way. _(Decision D-C.)_                                                                                                                                                               | S    |

**Status: done** (branch `audit-fixes`). Notes on what landed:

- 4.1: `_should_track_path` tracks every path except `default_excluded_prefixes()` (Python install and
  site-packages, `~/.cache`, `~/.config`, `~/.ipython`, `~/.jupyter`, `~/.local`, Jupyter runtime/data/config,
  `/proc`, `/sys`, `/dev`, `/etc`, `/usr`, `/lib*`, `/run`, `/var/lib`, `/var/cache`), `__pycache__`, explicit
  excludes (checkpoint storage) and the temp-dir entries FlowBook and libraries create (`flowbook_*`,
  `joblib_*`, `loky-*`, `pymp-*`, `matplotlib-*`, ...). Other temp files are tracked (D-D). A path under the
  notebook directory is always tracked. `_should_overlay` is unchanged (notebook directory only).
- 4.2: new `kernel_support/native_io.py` wraps pyarrow parquet/feather/csv/orc/json, pandas
  `read_/to_` parquet/feather/orc/hdf, `h5py.File` and `tables.open_file`. Wrappers install lazily at each
  cell start for modules already imported (FlowBook imports none of them). In full mode, writes under the
  notebook directory go to the overlay. `numpy.save`/`load` already went through `open` and needed nothing.
- 4.3 (D-C): the kernel starts in tracking-only mode; `FLOWBOOK_VIRTUAL_FS=1` or `%virtual_fs on` selects the
  overlay. To keep rejected cells from leaving files behind, tracking-only mode now keeps a per-cell **undo
  log**: before a cell's first write of a path, the path's state is copied (or noted as absent), and
  `_restore_checkpoint` applies it. The baseline kernel keeps the overlay (it isolates benchmark runs).
- Smoke test (`test_joblib_and_matplotlib_smoke`): `joblib.Parallel(n_jobs=2)` and matplotlib run clean.
- Existing tests updated on purpose: five `test_virtual_fs.py` tests that asserted paths outside the notebook
  directory are untracked.

**Exit criteria.** AUDIT-7/8 tests pass, and `test_virtual_fs.py` is updated for the split scopes. Smoke-test a
joblib/loky `n_jobs=2` model fit and matplotlib inside the kernel, to show nothing outside the notebook directory
is redirected.

## Phase 5 — Clients: frontend, MCP and protocol

| #   | Issue           | Change                                                                                                                                                                                                                                                                                                                                        | Size |
| --- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| 5.1 | F1              | `executionhook.ts:308-332`: key edit listeners on the cell **model** instance, not the id; re-attach when a model with a known id is re-inserted (a JupyterLab move).                                                                                                                                                                         | S    |
| 5.2 | F2              | Keep one comm per notebook/kernel (`Map<NotebookPanel, IComm>`). Send `cell_edited` and `notebook_structure` on the comm of the notebook where the event happened, and flush the edit debounce on tab switch.                                                                                                                                 | M    |
| 5.3 | F3, F4          | On (re)connect and after a kernel restart, send `sync`. The kernel's sync reply includes the executed-cell set and the stale set; the frontend rebuilds `_executedCells` and `StalenessManager` from it. The toolbar's "unrun" uses the kernel's never-executed set instead of `executionCount === null`.                                     | M    |
| 5.4 | F5              | Treat whitespace-only cells that the kernel has `R`/`W` for as **stale-visible**: highlight them, offer them in the toolbar, and let running an empty cell clear its writes (a delete-like transition).                                                                                                                                       | S    |
| 5.5 | AUDIT-23        | MCP `session.py:738-743,976`: treat `stale_cells` from **any** metadata (including `cell_id == ""`) as the absolute set, as the frontend does.                                                                                                                                                                                                | S    |
| 5.6 | AUDIT-22        | Before every execute and structure send, MCP re-reads the live order (Contents API / Y.js). Add a monotonic `structure_rev` to `notebook_structure`; the kernel ignores an older revision and replies with the current order. After 1.7, a stale order can no longer leave a cell wrongly clean; this keeps the two clients' orders the same. | M    |
| 5.7 | P1              | Add `unrecoverable_mutation` and `stale_read` to TS `PredicateType` (`types.ts:145-149`), plus a shared parity fixture for `ErrorType`. Rename the server's `FlowbookKernelClient` (`server/kernel_manager.py:12`) to `ServerKernelClient`, to end the name clash with `kernel/flowbook_client.py`.                                           | S    |
| 5.8 | AUDIT-1 via MCP | Make MCP `move_cell` send the new order, so the kernel applies the Phase 1.7 rule; nothing more to do once 1.7 lands. Add an MCP-level test.                                                                                                                                                                                                  | S    |

**Exit criteria.**

- `audit_repros.spec.ts` (`it.failing`), `test_paper_audit_protocol.py` and `test_paper_audit_mcp.py` all pass.
- Jest and Python parity tests (`test_frontend_parity.py`) stay green.

**Status: done** (branch `audit-fixes`), except `structure_rev`. Notes on what landed:

- 5.1 (F1): edit listeners and debounce timers are keyed by the cell's shared model, so a moved cell keeps
  reporting edits. Every edit is reported, not only edits to cells the frontend saw run; the kernel ignores a
  `cell_edited` for a cell it has no record of.
- 5.2 (F2): one comm per notebook panel. `sendCommand` goes to the panel the event happened in; commands sent
  while that panel's comm is down are queued and flushed on connect. A background tab's kernel change
  reconnects that tab's comm.
- 5.3 (F3, F4): on reconnect the frontend sends `notebook_structure` and `sync`. On a kernel restart every code
  cell becomes stale with reason `never_executed` until the kernel says otherwise.
- 5.4 (F5): an emptied cell the kernel has a record of stays stale-visible (highlight, toolbar). Running it
  sends an empty execute with its cell id, which the kernel treats as a delete-like run (R = W = ∅).
- 5.5 (AUDIT-23): MCP replaces its stale set with `stale_cells` from every metadata message. It now also reads
  the real `{"flowbook": …}` IOPub payload: before, it read only the shape an old unit test used, so updates
  caused by JupyterLab never reached MCP. A `cell_edited` reply updates only the stale set.
- 5.6 (AUDIT-22): MCP re-reads the live order (Contents API, bypassing the rate limit) before every execute and
  every structural tool. **`structure_rev` was not added:** each client would keep its own counter, so a
  revision number cannot order two clients' sends without a shared source (the Y.js document). Since 1.7, a
  stale order can no longer leave a cell wrongly clean. Still open: MCP's whole-notebook Contents API PUT can
  revert a JupyterLab move made between MCP's re-read and its PUT.
- 5.7 (P1): `PREDICATE_TYPES` in `types.ts` includes `unrecoverable_mutation` and `stale_read`, checked
  against the new shared fixture `fixtures/error_types.json` by jest and `test_frontend_parity.py`. The server
  client is now `ServerKernelClient` (alias `FlowbookKernelClient` kept).
- 5.8: MCP `move_cell` sends `notebook_structure` and applies the reply's stale set; new
  `flowbook/mcp/tests/test_structure_sync.py` (8 tests, two against a real shared kernel).

## Phase 6 — Specs, docs and the paper

| #    | Issues                             | Change                                                                                                                                                                                                                                                                                                                                                                                          | Size |
| ---- | ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| 6.1  | FD-1, D2, CR-6                     | Adopt one predicate naming everywhere. Recommended: the paper's names (`WriteAboveRead`, `NoReadAboveWrite`, `NoWriteBelowRead`) in the spec, UI strings and docs, with code identifiers renamed or aliased. The wire protocol keeps its current `error_type` strings plus a mapping table, to avoid breaking clients. Rename the `Figure4/5/6`/Healthcare test classes to the paper's figures. | M    |
| 6.2  | FD-2, FD-3, FD-8, FD-7             | `FORMAL_DEVELOPMENT.md` §1–§6: replace with a pointer to the supplement plus a summary in its notation. Def. 2.2 becomes the invariant (now enforced after 1.8), and Progress is added. `lean-proofs/` is cited as the mechanization. Remove the §10 weakened predicates once Phase 1 makes them unnecessary.                                                                                   | M    |
| 6.3  | FD-4, FD-9, FD-10                  | Add a "Refinement" section: why `RecoverableMutation` establishes the supplement's "evaluation writes only `w`" assumption; the coverage obligation for ▷ (every column access is attributed, or the conservative default of 3.1 applies); and how files, uncopyables, `%diagnostic`, continue mode, id-less executions and magics map onto the model.                                          | M    |
| 6.4  | FC-3–FC-6, FC-10, CR-1, CR-4, CR-5 | Fix the implementation map and the stale statements: the WBR enforcement, which function implements BackwardStale, the comm/`flowbook_update` protocol, `R_i` as a `ReadLocSet`, §11.3 notation, delete the CR-1 "granularity rule", the CR-4 "bridging" wording, and the CR-5 path.                                                                                                            | S    |
| 6.5  | FC-7, FC-8, FC-9                   | Remove "Sound but conservative" until Phases 1–3 land, then restate it with the coverage obligation. Add the element-wise rule (3.3). Describe the provenance side table (2.7).                                                                                                                                                                                                                 | S    |
| 6.6  | D1                                 | Keep both spec docs on the main line (restored on `paper-audit`). Restore or remove the citations of `analysis.md` and `main.tex`, and of `MCP_ARCHITECTURE.md` / `FRONTEND_TESTING.md` in `CLAUDE.md`. Fix the MCP tool count (32).                                                                                                                                                            | S    |
| 6.7  | D3                                 | Primer: replace the `df = df.fillna(0)` NoWriteBelowRead example, which itself violates NoReadAndWrite, with a clean one (e.g. `@A print(df.shape)` … `@C df.drop(columns=…, inplace=True)`).                                                                                                                                                                                                   | S    |
| 6.8  | FD-5, FD-6                         | Supplement: use splice notation in Fig. 8 [Std-Insert] and Fig. 9 [Inst-Insert] (`C' = C_{1..i-1}, c, C_{i..n}` etc.); fix the [Inst-Delete] proof prose to name ForwardStale (reads **and** writes) and BackwardStale.                                                                                                                                                                         | S    |
| 6.9  | D8, AUDIT-24, AUDIT-7              | Paper §4.5/§5: state the VFS default (or the new tracking-only default), that the evaluation ran with `continue_after_violation`, and any remaining file-I/O limits.                                                                                                                                                                                                                            | S    |
| 6.10 | D9                                 | Build and check `lean-proofs/` in CI (needs the toolchain host allowed). If the move/insert/delete code is restructured in 1.7, add a test that replays the Lean kernel's reference scenarios (`Figures 3 and 4`) against the Python enforcer.                                                                                                                                                  | M    |

**Status: done for this repository; 6.8–6.10 not done here.** Notes:

- 6.1: docs, the primer, the slash commands, code comments and log messages use the paper's names. Wire
  `error_type` strings, code identifiers and timer keys (`check:NoWriteAfterRead`, which earlier timing files
  use) are unchanged; `FORMAL_DEVELOPMENT.md` has the mapping table. `lean-proofs/README.md` keeps the old names
  because they are the Lean identifiers. The `Figure4/5/6` and Healthcare test classes were not renamed.
- 6.2–6.5: `FORMAL_DEVELOPMENT.md` points to the supplement and `lean-proofs/`, states Def. 2.2 as the
  invariant and lists Progress; has a refinement note for RecoverableMutation (§3.2) and the coverage
  obligation for reads (§8.1); the interactions table (§9.4); fixed implementation-map rows, protocol section,
  §11.3 notation and "Sound but conservative"; the element-wise rule and provenance side table.
- 6.6: `CLAUDE.md` no longer cites the deleted `MCP_ARCHITECTURE.md` / `FRONTEND_TESTING.md`, and the MCP tool
  count is 32. `main.tex`/`analysis.md` references in code now point to the supplement.
- 6.7: the primer's NoWriteBelowRead example is `@B print(df.shape)` then `@C df['feature'] = …`.
- 6.8, 6.9: the paper and supplement sources are not in this repository; the changes stand as written above.
- 6.10: Lean in CI needs the Lean toolchain host allowed; not done.

## Phase 7 — Re-measure FlowBookEval and update the paper

**Status: not done** (excluded for now).

1. Record the FlowBook commit (`audit-fixes` head) in `PROVENANCE.md`.
2. Rerun step A on all 61 notebooks (cluster). Diff the flagged cells against `data/baseline/cell_categories.tsv`
   by notebook and code index.
   - **Expected additions:** element-wise writes (3.3, about 1 cell by static estimate); show-then-add-column
     (3.2, about 4 cells); possibly more from the conservative reads (3.1).
   - **Expected removals:** `wlyp` and possibly `mpfv` (3.4), and `tltm`, `deds`, `vygp`, `shie`, `hbvx` (3.13).
3. Run steps B, C, R and S **only on the changed cells** (their harnesses take a cell list). Then run
   `analysis/rerun_breakdown.py`.
4. Rerun the overhead measurement (RQ1): Phase 2 and 3 change checkpoint and tracking cost.
5. Step D/E repairs: re-verify the 48 repaired notebooks under the new FlowBook (C-full only). Re-run the agent
   only on notebooks whose verification changes.
6. Update the paper's numbers, figures and the 5% false-positive claim. Note the new commit in the artifact.

---

## Decisions needed before starting (recommended choice first)

| ID  | Question                                                | Options                                                                                                                                                   |
| --- | ------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| D-A | NoWriteBelowRead against stale earlier cells (AUDIT-12) | **Check all earlier cells (match the supplement and Lean)** · keep clean-only and prove the weaker invariant                                              |
| D-B | Element-wise DataFrame updates (AUDIT-4)                | **Model as column read + write (rejected when the column is from an earlier cell; allowed on own frames)** · reject outright, as the paper's wording says |
| D-C | VFS default (D8)                                        | **Tracking-only by default, overlay opt-in** · keep the overlay with a visible notice                                                                     |
| D-D | Track files under `/tmp` (AUDIT-7)                      | **Track `/tmp` except FlowBook's own temp dirs** · exclude `/tmp` and document it                                                                         |
| D-E | Precision of MOVE (AUDIT-1)                             | **Literal delete + insert now (matches the proof)** · a precise rule later, with a Lean proof                                                             |
| D-F | Predicate naming (FD-1)                                 | **Paper names in docs/UI, wire strings unchanged** · rename everything, including the protocol                                                            |
| D-G | Re-measure the evaluation (Phase 7)                     | **Rerun step A, and B/C/R/S on changed cells only** · full rerun of every step                                                                            |

## Order and dependencies

```
Phase 0 ──► Phase 1 ──► Phase 2 ──► Phase 3 ──► Phase 7 (eval)
              │            │          │
              │            └──────────┴──► Phase 4
              └──► Phase 5 (5.5–5.8 need 1.7; 5.1–5.4 independent)
Phase 6 runs alongside: each phase updates the spec; 6.x is the final pass.
```

Rough size (one person): Phase 0 ≈ 1 day · Phase 1 ≈ 5–6 days · Phase 2 ≈ 4 days · Phase 3 ≈ 8–10 days ·
Phase 4 ≈ 3 days · Phase 5 ≈ 4 days · Phase 6 ≈ 4 days · Phase 7 ≈ 2 days of work plus cluster time.
Phases 1, 2 and 5 can proceed in parallel once Phase 0 is in.

## Issue → plan index

| Issue      | Step     | Issue         | Step      | Issue       | Step     |
| ---------- | -------- | ------------- | --------- | ----------- | -------- |
| AUDIT-1    | 1.7, 5.8 | AUDIT-13      | 2.3       | T1          | 3.1      |
| AUDIT-2    | 1.6      | AUDIT-14      | 2.4       | T2          | 3.2      |
| AUDIT-3    | 1.5      | AUDIT-15      | 2.6       | T3          | 3.4      |
| AUDIT-4    | 3.3      | AUDIT-16      | 2.1       | T4          | 3.5      |
| AUDIT-5    | 1.3      | AUDIT-17      | 2.2       | T5          | 3.6      |
| AUDIT-6    | 1.11     | AUDIT-18      | 2.5       | T6          | 3.7      |
| AUDIT-7    | 4.1, 4.2 | AUDIT-19      | 2.7       | T7          | 3.8      |
| AUDIT-8    | 3.11     | AUDIT-20      | 1.10      | T8          | 3.9      |
| AUDIT-9    | 1.1      | AUDIT-21      | 1.9       | T9          | 3.10     |
| AUDIT-10   | 1.2      | AUDIT-22      | 5.6       | T10         | 2.3      |
| AUDIT-11   | 2.6      | AUDIT-23      | 5.5       | F1–F5       | 5.1–5.4  |
| AUDIT-12   | 1.8      | AUDIT-24      | 1.12, 6.9 | AUDIT-25    | 1.13     |
| P1         | 5.7      |               |           |             |          |
| D1         | 6.6      | D2            | 6.1       | D3          | 6.7      |
| D4         | Phase 0  | D5            | Phase 0   | D6          | Phase 0  |
| D7         | Phase 0  | D8            | 4.3, 6.9  | D9          | 6.10     |
| FD-1       | 6.1      | FD-2, 3, 7, 8 | 6.2       | FD-4, 9, 10 | 6.3      |
| FD-5, 6    | 6.8      | FC-1          | 1.7       | FC-2        | 1.5      |
| FC-3       | 1.6, 6.4 | FC-4–6, 10    | 6.4       | FC-7        | 3.1, 6.5 |
| FC-8       | 3.3, 6.5 | FC-9          | 2.7, 6.5  | FC-11       | 1.3      |
| CR-1, 4, 5 | 6.4      | CR-2          | 3.2       | CR-3        | 3.12     |
| CR-6       | 6.1      | CR-7          | 1.5       | CR-8        | 3.1      |
