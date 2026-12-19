# FlowBook paper-conformance audit

**Scope.** I compared the paper (*FlowBook: Dynamic Enforcement of Output Consistency in Computational
Notebooks*, FSE submission, 20 pp.) and the Lean development in `lean-proofs/` with the implementation on
branch `submission-v3` (commit `2893bf9`). I checked the system by reading the code and by driving a real
`flowbook_kernel` through interactive sessions. No product code was changed. Every issue below has a
regression test that encodes the behavior the paper requires. Each such test is a **strict xfail** (Python)
or `it.failing` (Jest): it fails today, and the suite reports it the day a fix lands, so the marker can then
be removed.

**Environment.** Python 3.13, pandas 3.0.5 (CI also tests 2.2.3), real kernel via `jupyter_client`.

**The key check** is the paper's guarantee (§3.6, Lean `OutputConsistency.lean`): *when every cell is
CLEAN, every recorded output equals the output of a fresh top-to-bottom run.* A scenario that ends with all
cells clean but a different output is labeled **SOUNDNESS** below.

## Summary

| Severity | Issues |
|---|---|
| SOUNDNESS: all cells clean, outputs inconsistent | AUDIT-1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 20, 21, 22; T1, T4, T5, T6, T7, T8, T9, T10; F1, F2, F3 |
| Bookkeeping / UI shows the wrong stale set | AUDIT-9, 10, 11, 23; F4, F5 |
| False positive: valid cell rejected | AUDIT-8, 17, 18, 19; T3 |
| Data corruption of the user's live objects | AUDIT-16 |
| Divergence from the paper's definitions (not unsound) | AUDIT-12, 24; T2 |
| Documentation, tests, packaging, CI | D1–D9 |

## Suggested fix order

1. **Make the analysis match the verified model** (small, local changes in `reproducibility_enforcer.py`):
   - AUDIT-1: move = delete + insert.
   - AUDIT-2: WriteAboveRead over typed locations, with no namespace exemption.
   - AUDIT-3: dropped-write last-writer search uses "covers".
   - AUDIT-5: union of tracked and diff writes.
   - AUDIT-12: check all earlier cells.
   - AUDIT-9: copy `CellStatus` in the snapshot.
   - AUDIT-10: send the full stale set on rejection.
2. **Make read tracking conservative for DataFrames** (T1/T2): an unattributed read means every column plus
   `Cols(df)`. This single change closes the largest class of all-clean inconsistencies found.
3. **Detect source changes in the kernel** (AUDIT-20): compare the stored fingerprint on every execute. This makes
   F1–F3 and any non-FlowBook client harmless.
4. **Element-wise updates** (AUDIT-4): reject them, as the paper says, or model them as read + write.
5. **Checkpoint fidelity** (AUDIT-13–18): use a strict diff, never mutate live objects, preserve view aliasing.
6. **Escape hatches** (AUDIT-6, 7, 21; T4–T9): id-less executions, native and out-of-cwd I/O, `__main__`, magics.
7. **Housekeeping** (D1–D9): add the missing spec, run the full suite in CI, pin `mcp<2`, and align names and
   figure numbers with the paper.

New tests, all on branch `paper-audit`:

| File | What | Today |
|---|---|---|
| `flowbook/kernel/tests/test_paper_audit_realkernel.py` | core rules, real kernel | 16 xfail, 5 pass |
| `flowbook/kernel/tests/test_paper_audit_unit.py` | same rules on the enforcer, no kernel (fast) | 6 xfail, 1 pass |
| `flowbook/kernel/tests/test_paper_audit_checkpoint.py` | checkpoint, diff, rollback | 18 xfail |
| `flowbook/kernel/tests/test_paper_audit_protocol.py` | kernel-side protocol | 3 xfail |
| `flowbook/kernel/tests/test_paper_audit_tracking.py` | read/write capture (T1–T10), real kernel | 26 xfail |
| `flowbook/mcp/tests/test_paper_audit_mcp.py` | MCP staleness bookkeeping | 2 xfail |
| `src/flowbook/tests/audit_repros.spec.ts` | frontend (Jest) | 6 `it.failing`, 1 pass |

Tests that pass today guard paper claims I verified hold: Figure 2 is rejected, reads inside functions are
tracked, rebinding a frame marks the cell that added columns stale, `del` of a variable read above is
rejected, `df.at` writes are rejected, and delete triggers forward staleness.

---

## 1. Core analysis: staleness and predicates (`flowbook/kernel/reproducibility_enforcer.py`)

### AUDIT-1 — Moving a cell ignores write-write overlap and never marks the moved cell stale (SOUNDNESS)
- **Paper:** "moving a cell behaves as a deletion followed by an insertion" (§3.5). Lean defines
  `[Inst-Move-*]` as `delete` (forward/backward retag with `W'' = ∅`) followed by `insert` of a fresh **stale**
  cell.
- **Code:** `_handle_moves` (`reproducibility_enforcer.py:771-949`) only looks at "crossed" cells and only at
  read-write conflicts (`wlocs_conflict_rlocs`). There is no write-write check, the moved cell is not made
  stale unless it reads a crossed cell's writes, and cells that were not crossed are never examined.
- **Repro:** `M: y = 1`, `X: y = 2`, `Z: print(y)`. Run M, X, Z, then move M below X. All cells are clean and Z
  shows `2`; a fresh run gives `1`.
- **Reach:** MCP `move_cell`, the CLI and any client that sends a single reordered `notebook_structure`.
  JupyterLab's own drag-move arrives as delete then insert (see F1), which takes the delete path.
- **Fix:** implement MOVE literally as `_handle_deletions([cell])` followed by insert (fresh stale cell), as
  in Lean. A more precise rule must still apply `▷▷` and examine every cell between the old and new position.
- **Tests:** `test_move_past_cell_writing_same_variable`, `test_move_marks_write_write_overlap_and_moved_cell_stale`.

### AUDIT-2 — WriteAboveRead exempts any name already in the namespace, and never checks columns (SOUNDNESS)
- **Paper/Lean:** `R_i ⊆ ⋃W_{1..i-1}`, at location granularity.
- **Code:** `_check_write_before_read` (`:1820-1891`) only flags reads that are absent from the namespace
  (`if var not in ns_dict`). Any name still in the store passes: a name written by a deleted cell, by a cell
  edited to stop writing it, or by a rejected-then-rolled-back cell. Only `reads_before_writes` names are
  checked; `Col`, `Cols`, `Rows` and `File` reads never are.
- **Repro 1:** `A: x = 5`; run; edit A to `y = 1`; run; add `B: print(x)`. All clean, B shows `5`, fresh run
  gives `NameError`.
- **Repro 2:** delete the only writer of `x`, then run a new reader. It is accepted.
- **Fix:** check `R_i ⊆ ⋃W_{1..i-1}` over typed locations. For genuinely ambient state (injected variables),
  use an explicit allow-list or a synthetic "cell 0" writer, analogous to the paper's implicit file-writer
  cell, rather than "currently present in the namespace".
- **Tests:** `test_read_of_name_no_longer_written_after_edit`, `test_read_of_name_whose_only_writer_was_deleted`,
  `test_write_above_read_has_no_ambient_exemption`, `test_write_above_read_checks_columns`.

### AUDIT-3 — Backward staleness for a dropped column write misses the cell that created the frame (SOUNDNESS)
- **Paper/Lean:** if rerun cell i no longer writes ℓ, the *last writer of ℓ above i* becomes stale.
- **Code:** the dropped-write pass (`:2161-2184`) finds the last writer with `write_conflicts_write`, and
  `Var(df) ▷▷ Col(df,c)` is false (`locations.py:493-527`). The cell that created `df`, and therefore
  originally wrote column `c`, is never found. Note that `_handle_deletions` matches by variable name and
  does find it.
- **Repro:** `A: df = pd.DataFrame({'c': [1, 2]})`, `B: df['c'] = [10, 20]`, `C: print(df['c'].sum())`. Edit B
  to `df['d'] = [0, 0]` and rerun B and C. All clean, C shows `30`; a fresh run gives `3`.
- **Fix:** have a `Var(d)` write (or its diff-derived `Col` writes) count as writing every column of the frame
  it creates, or use a "covers" relation for the last-writer search. Keep delete and rerun consistent.
- **Test:** `test_dropped_column_write_marks_creator_stale`.

### AUDIT-4 — Element-wise DataFrame updates are accepted; the paper's own Figure 5a ends all-clean inconsistent (SOUNDNESS + divergence)
- **Paper §4, Fig. 5b:** element-wise updates (`df.loc`, `df.iloc`, `df.at`, `inplace=True`) are rejected and
  full-column assignment is required.
- **Code:** `df.loc[...] = v` and `df.iloc[...] = v` are tracked as `Col(df, c)` writes. The column is then in
  `tracking.column_writes`, so the change counts as "recoverable" (`:1170-1188`) and is accepted unless an
  earlier cell read that column. `df.at` is rejected; `inplace=True` is rejected as NoReadAndWrite plus
  unrecoverable mutation.
- **Repro (exactly Fig. 5a):** A, B: `df.loc[0,'x']=4`, C: `df.loc[1,'x']=5`, D. Edit C to `df.loc[2,'x']=6` and
  rerun C and D. All clean, D shows `[4, 5, 6]`; a fresh run gives `[4, 0, 6]`.
- **Fix:** treat partial-column writes (`loc`/`iloc` setitem with a row selector, `mask`/`where(inplace)`,
  `update`, …) as reads plus writes of the column (NoReadAndWrite), or reject them as the paper says. The
  existing `TestFigure4_ElementWiseMutation` passes only because it feeds hand-written tracking with a column
  *read*; see D4.
- **Tests:** `test_figure5a_elementwise_update_scenario`, `test_elementwise_update_rejected[loc|iloc]`
  (`[at]` passes).

### AUDIT-5 — NoReadAboveWrite (code: NoReadBeforeWrite) builds a later cell's writes from its diff alone (SOUNDNESS)
- **Code:** `_check_forward_contamination` (`:1593-1615`) and `_writes_of` use
  `changes_to_write_locs(typed_changes)` *instead of* the stored write set whenever the later cell's diff is
  non-empty. A rebinding to an unchanged value is absent from the diff, so it disappears from `W_later`.
- **Repro:** `L: import random; y = 2; t = random.random()`. Run L twice; insert `E: print(y)` above L. E is
  accepted and clean, showing `2`; a fresh run gives `NameError`.
- **Fix:** use the union (stored `W_j` ∪ diff-derived), which is what `compute_cell_write_locs` already does
  for the other predicates.
- **Test:** `test_read_above_writer_whose_rerun_left_value_unchanged`.

### AUDIT-12 — NoWriteBelowRead (code: NoWriteAfterRead) only considers CLEAN earlier cells (divergence)
- **Paper/Lean:** `W_i ∩ ⋃R_{1..i-1} = ∅` over *all* earlier cells (`RerunConsistent.noWriteAfterRead`).
- **Code:** `_check_backward_mutation_new` skips stale earlier cells (`:1779-1783`).
- **Repro:** A `x=1`, B `print(x)`, edit B (now stale), run C `x=2`: accepted. Rerunning B is then rejected
  (NoReadBeforeWrite), so B is stuck.
- **Effect:** not unsound, but a clean cell violates Lean's `RerunConsistent`, so the mechanized invariant
  does not describe the implementation.
- **Fix:** check every earlier executed cell, or document and prove the weaker rule.
- **Tests:** `test_write_of_location_read_by_stale_earlier_cell_rejected`, `test_no_write_after_read_considers_stale_cells`.

### AUDIT-24 — Other differences from the formal model (divergence, documented only)
- **`continue_after_violation`:** accepted NoWriteAfterRead and UNRECOVERABLE_MUTATION violations leave the
  cell **CLEAN** (`:1366-1385`). The paper's evaluation (§5) used this mode. This should be stated: a clean
  cell there is not rerun consistent.
- **Cells absent from the cell order:** a cell whose id is not in the order is recorded with no predicate
  checks (`:1212-1237`). It stays stale, so this is safe, but nothing reports the skipped checks.
- **Location model:** the paper's model is `x | d.c` (with attributes in §4.2). The code adds
  `Cols(d)`/`Rows(d)`/`File(p)` and a non-intersection `▷`/`▷▷`. This is fine, but the paper should say that
  the predicates use `▷` rather than `∩`. Two consequences: `Var(x) ▷ Col(x,c) = false`, which is what makes
  AUDIT-3 possible, and soundness relies on `Var(x)` always accompanying column reads.
- **Predicate names:** the paper's names differ from the code and the UI (`WriteAboveRead` /
  `NoReadAboveWrite` / `NoWriteBelowRead` vs `write_before_read` / `no_read_before_write` /
  `no_write_after_read`). Users and reviewers see the code names in violation messages, and the Lean files
  and the primer use the code names. See D2.

## 2. Kernel execution and rollback (`flowbook/kernel/flowbook_kernel.py`, `notebook_state.py`)

### AUDIT-6 — Executions without a cell id bypass all checks (SOUNDNESS)
- **Code:** `if tracking and self._cell_id:` (`flowbook_kernel.py:1622`). Code from a console attached to the
  notebook kernel, a debugger or variable-inspector evaluation, or any client that does not send `cell_id`
  runs with no checkpoint, check or staleness update.
- **Repro:** run A `x=1` and B `print(x)`; execute `x = 99` without a cell id; rerun B. All clean, B shows `99`;
  a fresh run gives `1`.
- **Fix:** treat id-less executions as cells above all others that must not write any tracked location
  (reject any write to `⋃R`), or at least mark readers stale.
- **Test:** `test_execution_without_cell_id_is_not_invisible`.

### AUDIT-9 — Rollback restores a status object that `check()` mutated, so a rejected edited cell becomes CLEAN (SOUNDNESS of bookkeeping)
- **Code:** `snapshot_cell_state` stores the live `CellStatus` (`notebook_state.py:277-299`). `check()` then
  mutates it in place: `clear_pre_execution_reasons` sets `is_clean = True`, and `add_reason` adds reasons
  (`:1327-1364`). `restore_cell_state` puts the mutated object back.
- **Repro:** A `x=0`, B `print(x)`; edit B to `x = x + 1` → rejected. B is now reported **clean**, with its old
  read/write sets and a source that differs from them. For a never-run cell, the restored status carries a
  stale `no_write_after_read` reason instead of `NEVER_EXECUTED`.
- **Fix:** snapshot a copy (`CellStatus(is_clean, set(reasons))`) and the fingerprint.
- **Tests:** `test_rejected_rerun_of_edited_cell_stays_stale`, `test_rollback_after_rejected_rerun_keeps_edited_cell_stale`,
  `test_rollback_restores_never_executed_reason`.

### AUDIT-10 — The metadata sent with a rejection says `stale_cells: []`; the frontend replaces its stale set with it (UI)
- **Code:** a rejected `check()` returns `stale_cells=[]` (staleness propagation is skipped).
  `_display_execution_result` sends that as the absolute stale set (`flowbook_kernel.py:2051-2066`), and
  `StalenessManager.updateFromMetadata` replaces its set (`stalenessmanager.ts:103-108`).
- **Effect:** after any rejected run, every stale marker disappears from the UI, and the "Run next stale"
  toolbar loses track.
- **Fix:** send `self._enforcer.get_stale_cells()` after rollback.
- **Test:** `test_rejection_metadata_reports_current_stale_cells`.

### AUDIT-11 — Every rollback deletes variables that could not be checkpointed (robustness)
- **Code:** `MemoryCheckpoints.restore` deletes every checkpointable-named variable and re-adds the copies
  (`memory_checkpoint.py:2722-2737`). Uncopyable objects (generators, iterators, file handles) are not in the
  copy, so they vanish.
- **Repro:** `A: g = (i for i in range(3))`; an unrelated cell raises `1/0`; `g` is gone, yet A is still
  CLEAN. This contradicts the comment at `flowbook_kernel.py:1514` ("keep the object alive but block
  subsequent reads").
- **Fix:** restore only the keys the checkpoint holds, and leave blocked or uncopyable bindings alone.
- **Test:** `test_uncopyable_variable_survives_unrelated_error`.

### AUDIT-20 — A cell that raises keeps CLEAN status and its old read/write sets (SOUNDNESS)
*Found by the frontend agent; I confirmed it.*
- **Code:** on `status == "error"` the kernel restores and returns without touching analysis state
  (`flowbook_kernel.py:1605-1609`). If `cell_edited` did not arrive first (see F1–F3, or a plain Jupyter
  client), the cell stays CLEAN with its new source.
- **Repro:** A `x=1`, B `y=x+1`, C `print(y)`; run B as `y = x+100; raise ...` without `cell_edited`. Nothing is
  stale; a fresh run gives `NameError` for C.
- **Fix:** the kernel already stores each cell's AST fingerprint. On every execute, compare it with the
  executed source and apply `[Inst-Edit]` on a mismatch. Mark the cell stale on the error path.
- **Test:** `test_exception_in_rerun_of_new_source_leaves_cell_clean`.

### AUDIT-21 — Reruns that skip the enforcer apply forward but not backward staleness (SOUNDNESS)
*Found by the frontend agent; I confirmed it.*
- **Code:** comment-only, `!shell`, `%diagnostic` and allow-listed-magic cells go through
  `_execute_without_enforcer`, which propagates forward staleness for the dropped writes, then
  `set_clean`. BackwardStale is never applied.
- **Repro:** A `x=1`, B `x=2`, C `print(x)`; edit B to `# x = 2`, run B and C. All clean, C shows `2`; a fresh
  run gives `1`.
- **Fix:** apply the same dropped-write backward pass as `check()`.
- **Test:** `test_comment_only_rerun_skips_backward_staleness`.

### AUDIT-22 — With a shared kernel, the last client to send a cell order wins (SOUNDNESS in shared mode)
*Found by the frontend agent; I confirmed it.*
- JupyterLab moves reader R above writer W, and the kernel correctly marks R stale. MCP, with a stale copy of
  the order, runs R and resets the kernel's order. R becomes clean, and JupyterLab is told nothing is stale.
- **Fix:** version the structure (a document revision), or reject an order older than the last one applied.
- **Test:** `test_second_client_stale_order_silently_reverts_move`.

## 3. Files (`flowbook/kernel_support/virtual_fs.py`)

### AUDIT-7 — File I/O outside the kernel's working directory, or through native code, is untracked (SOUNDNESS)
- **Paper §4.5:** FlowBook "interposes on `open` and related I/O functions to record file paths".
- **Code:** only paths under `os.getcwd()` at kernel start are tracked (`virtual_fs.py:297-317`,
  `base_kernel.py:54`), and only Python-level `open`/`os.*`/`shutil.*` calls are intercepted. pyarrow
  `read_table`/`write_table` (and so parquet and feather I/O), HDF5 and other native readers bypass it.
  Kaggle-style absolute data paths (`/kaggle/input/...`) are outside cwd.
- **Repro:** A writes `[1]` with `pq.write_table`, B reads it, C overwrites with `[5]`. C is accepted, all clean;
  B reruns to `[5]`, while a fresh run gives `[1]`. The file write also escapes the VFS overlay and the rollback.
- **Fix:** track all paths (excluding only FlowBook's own directories), and wrap the common native entry
  points (`pyarrow.parquet`, `pyarrow.feather`, `pandas.read_parquet`/`to_parquet`, `np.load`/`np.save` via
  fds, `h5py`). Otherwise state the limitation in §4.5.
- **Tests:** `test_native_file_write_conflicts_with_earlier_read`, `test_file_outside_working_directory_is_tracked`.

### AUDIT-8 — `DataFrame.to_parquet` to a fresh file is rejected as NO_READ_AND_WRITE (false positive)
- The existence and stat probes pandas makes before writing are recorded as file reads, and the following
  write then conflicts with them.
- **Fix:** do not record `exists`/`stat`/`isdir` on a path the same cell then writes, or model existence probes
  separately from content reads.
- **Test:** `test_to_parquet_fresh_file_is_accepted`.

## 4. Checkpoint, diff and rollback (`flowbook/kernel_support/{memory_checkpoint,deepcopy,diff}.py`)
*Found by the checkpoint agent. I re-ran all 18 repros and saw each fail for the stated reason.*

### AUDIT-13 — The diff misses in-place changes between values that compare `==` but print differently (SOUNDNESS)
- **Cause:**
  - `Diff(strict=False)` (`memory_checkpoint.py:1938`; `diff.py:1404-1427`) treats `1`, `1.0` and
    `np.int64(1)` as equal.
  - Floats are compared with `==` (`diff.py:1833`, and the array mask near `:2105`), so `0.0 == -0.0`.
  - `_compare_dict` ignores key order (`diff.py:4067`).
  - The DataFrame diff ignores `index.name`, `columns.name`, the index dtype when values are equal, and
    `attrs`.
- **Accepted in-place mutations** of an earlier cell's object (all cells clean, output differs from a fresh
  run): `d['a'] = d.pop('a')`, `L[0] = L[0]*1.0`, `L[0] = np.int64(L[0])`, `L[0] = -L[0]`,
  `np.negative(x, out=x)`, `df.index.name = 'id'`, `df.columns.name = 'c'`,
  `df.index = df.index.astype(float)`, `df.attrs['src'] = 'x'`.
- **Fix:** use type-exact comparison and compare floats bitwise or with `signbit`; compare dict key order;
  include the index and columns metadata and `attrs`.

### AUDIT-14 — Mutation through a bound method or `functools.partial` is missed (SOUNDNESS; hole in §4.4)
- `A: L=[1]; ap=L.append`, `C: ap(2)` is accepted. With `OPT_ACCESSED_VARS_ONLY`, only accessed variables and
  their deep aliases are diffed (`reproducibility_enforcer.py:1501-1512`). The alias walk treats bound
  methods as atomic and does not enter `partial.args` (`memory_checkpoint.py:1254-1265`), so `L` is never
  diffed.
- **Fix:** follow `__self__`, `__func__`, `partial.func/args/keywords` (and `__closure__`, already handled)
  in the alias index.

### AUDIT-15 — Rollback breaks numpy view aliasing and object identity (SOUNDNESS; §4.3 says aliases are preserved)
- After any rollback, `v = b[:2]` becomes an independent copy: `np.shares_memory(b, v)` changes from True to
  False with all cells clean. Every restored object also gets a new `id()`.
- **Fix:** preserve the `.base` relationship of views in the deep copy (copy the base once, re-slice), and
  restore only the variables that changed.

### AUDIT-16 — Taking a checkpoint rewrites object columns of the user's *live* DataFrame (data corruption)
- `deepcopy.py:1660-1670` assigns `df[col] = converted` on the original frame.
  - Decimal becomes float: `Decimal('0.3')` becomes `0.30000000000000004` in the next cell.
  - Object ints near 2**62 become `Int64` and overflow silently.
  - `date` values become `Timestamp`.
- **Fix:** never modify the source object; convert only inside the checkpoint, or not at all.

### AUDIT-17 — Reading an object-dtype Series is rejected as UNRECOVERABLE_MUTATION (false positive)
- `deepcopy.py:1736-1744` converts the dtype of the *copy*, so the diff reports a change that did not happen.
  Rollback then installs the converted copy, which changes object Series dtypes after any rollback.

### AUDIT-18 — Truncated diffs are reported as UNRECOVERABLE_MUTATION even when the variable was rebound (false positive)
- `_check_for_truncation` runs before recoverability classification (`reproducibility_enforcer.py:1117-1138`).
  Rebinding a dict with ≥10 changed entries, a DataFrame with ≥100 changed columns, or an object with ≥10
  changed attributes is rejected, including editing and rerunning the defining cell.
- **Fix:** skip the truncation error for variables in `tracking.writes`, or compute recoverability first.

### AUDIT-19 — `_flowbook_provenance` is stored in every DataFrame's `attrs` (robustness)
- Stored at `column_provenance.py:35`. `df.to_parquet` then raises
  `TypeError: ... DataFrameProvenance is not JSON serializable`, `json.dumps(df.attrs)` fails, and user code
  that inspects `attrs` sees it.
- **Fix:** keep provenance in a `WeakKeyDictionary`, not in user-visible `attrs`.

## 5. Frontend (`src/flowbook/*.ts`)
*Found by the frontend agent; I re-ran the Jest repros, which fail for the stated reason.*

### F1 — A moved cell loses its edit listener (SOUNDNESS)
- JupyterLab moves a cell by deleting it and inserting a new model with the same id. `_attachCellEditListener`
  skips ids it has seen before (`executionhook.ts:308-332`), so edits to a moved cell never send
  `cell_edited`. Combined with AUDIT-20, the cell can stay CLEAN with new source.

### F2 — One comm is shared by all open notebooks (SOUNDNESS + false positives)
- The single `_comm` is re-pointed at the foreground tab (`executionhook.ts:379-472`).
- An edit followed by a tab switch within the 1 s debounce sends `cell_edited` to the *other* kernel.
- A structural change in a background notebook sends its cell order to the foreground kernel, which made every
  cell there stale in the real kernel. The background kernel never hears about the change.

### F3 — Edits after a page reload are not reported (SOUNDNESS)
- `cell_edited` is only sent for ids in `_executedCells` (`executionhook.ts:345`), which is empty after a
  reload. The initial sync (`cell_id: ""`) does not refill it.

### F4 — After a kernel restart the UI shows everything clean, and "Run stale/unrun" does nothing (UI / Progress)
- `stalenessmanager.ts:170-177` clears the set on restart, and no `sync` is sent on reconnect.
- `toolbar.ts:150-152` keys "unrun" on `executionCount === null`, which survives a restart.

### F5 — Emptied cells are invisible stale cells (UI)
- Whitespace-only cells are never executed, highlighted or offered by the toolbar (`cellhighlighter.ts:187,207`,
  `toolbar.ts:147`). The kernel keeps their old writes, so downstream cells can be wrong while the UI looks
  clean.

**Parity:** the TS and Python `▷` matrix, the frame comparison and the ReasonType vocabulary are identical;
repo Jest passes 139/139 and `test_frontend_parity.py` 33/33. Drift: TS `PredicateType` (`types.ts:145-149`) lacks
`unrecoverable_mutation` and `stale_read`, which the kernel sends, and no fixture covers `ErrorType`.

## 6. MCP (`flowbook/mcp/session.py`)

### AUDIT-23 — MCP's stale set diverges from the kernel's
- `_stale_cells = (_stale_cells | stale) - {cell_id}` (`session.py:743`, also `:976`). For `cell_edited`
  metadata, `cell_id` is the edited cell, so MCP drops exactly the cell that just became stale.
- Metadata with `cell_id == ""` (structure updates, sync) is ignored (`:738`).
- Result: MCP reports "Stale: 0" while the kernel reports `[B]`, and the `run_actionable_*` tools skip B.
- **Fix:** treat `stale_cells` as the absolute set, as the frontend does.
- **Tests:** `test_mcp_drops_cell_edited_by_jupyterlab`, `test_mcp_ignores_structure_metadata`.

## 7. Read/write tracking

*Found by the tracking agent. I ported its repros into `test_paper_audit_tracking.py` (26 strict xfails), and
each one fails for the stated reason. It independently found AUDIT-9 (a rejected edited cell is reported clean) and
AUDIT-19 (provenance in `attrs`).*

**Root cause behind T1 and T2.** `tracking_to_readlocset` (`locations.py:685-759`) always adds `Var(df)` for a
DataFrame read. But `Var(df)` does not `▷`-conflict with `Col`/`Cols`/`Rows` writes (`locations.py:372-385`). So any
column read the pandas monkey-patches fail to record is simply lost. The paper (§4.1) says a read of `x` reads
everything reachable from `x`; the implementation is unsound by default rather than conservative.

| # | Severity | Issue | Repro (A creates `df`) | Observed | Proposed fix |
|---|---|---|---|---|---|
| T1 | SOUNDNESS | Column reads through derived frames, boolean masks, unlisted methods and in-cell aliases are dropped. Causes: `ALL_COL_READ_METHODS` is a whitelist (`column_tracking.py:163-185`), mask keys record nothing (`:52-73`), reads on unregistered objects are skipped (`:413`), and `d = df` registers the alias as a cell-local write (`tracking.py:224-243`). | B `df['a']=df['b']*1`; C `print(df[df['b']>0]['a'].tolist())`; edit B to `*2` | All clean, C `[3, 4]`, fresh `[6, 8]`. 21 of 23 readers miss it (`groupby`, `pipe`, `sort_values`, `loc[0]`, `merge`, `to_csv`, …). | When accesses cannot all be attributed, record `Cols(df)` plus every `Col(df,c)`; or attribute reads on derived frames back to their source. |
| T2 | Divergence §4.2 | Whole-frame reads (`print(df)`, `sum`, `corr`, `iloc[0]`, …) record per-column reads but not `Cols(df)`. | B `print(df)`; C `df['c']=9` | C accepted. B, still reported clean, would now print 3 columns. | Add `Cols(df)` for all-column readers. |
| T3 | False positive | `apply`/`eval`/`query` mark every column as read; `df.a = v` and `eval(..., inplace=True)` are recorded as reads. | `df['c'] = df.eval('a + b')`, then rerun unchanged | Rerun rejected as NO_READ_AND_WRITE; `df.a = 5` rejected while `df['a'] = 5` is accepted. | Parse `eval`/`query` expressions; treat `__setattr__` on an existing column as a pure write. |
| T4 | SOUNDNESS | Failed lookups and membership tests are not reads: `__getitem__` raises before tracking (`tracking.py:245-251`), and `get()`, `__contains__` and `keys()` are untracked. | A `y=0`; B `try: print(x) except NameError: …`; edit A to `x=1` | B `undefined`, fresh `1`, all clean. Same for `'x' in globals()`. This is the common caching idiom. | Record `Var(x)` before the lookup, even when it fails. |
| T5 | SOUNDNESS | IPython output variables `_`, `__`, `_N`, `Out` are excluded from R (`tracking.py:69-102`). | A `5`; B `print(_+1)`; edit A to `7` | B `6`, fresh `8`. | Treat these reads as reads of the producing cell, or block them. |
| T6 | SOUNDNESS | `import __main__; __main__.x` (and `sys.modules['__main__']`) bypasses TrackingDict and the diff (`flowbook_kernel.py:1342-1428`). | B `__main__.x = 1`, edited to `2`; C `print(x)` | `W_B = ∅`, C `1`, fresh `2`. The read direction fails the same way. | Route `user_module.__dict__` through the tracked mapping during execution. |
| T7 | SOUNDNESS | `_patch_var_expand` suspends tracking for `{x}` expansion in *all* magic arguments (`flowbook_kernel.py:1318-1340`). | B `%env V={x}` …; edit A | `R_B = ∅`, stale output. | Keep tracking enabled during expansion; filter only FlowBook's own frame copy. |
| T8 | SOUNDNESS | `_STATE_FREE_MAGICS` cells are set CLEAN with R=W=∅ (`flowbook_kernel.py:1898-1990`), but `%whos`/`%who`/`%pinfo` read state and `%precision`/`%config`/`%autocall` change later output. | A `%precision 2`, edited to `4`; B `3.14159` | B `3.14`, fresh `3.1416`, all clean. | Inspector magics read their arguments (or all variables); config magics write a pseudo-location every cell reads, or show the "outside guarantees" warning. |
| T9 | SOUNDNESS | `%%bash`/`%%sh`/`%%script` file effects are untracked and, unlike `!`, show no warning. | A `%%bash` writes a file; B reads it; edit A | B `hello`, fresh `bye`, all clean. | Treat these like `!` (warn), or write `File(*)`. |
| T10 | SOUNDNESS | `df.index.name = …` and `df.attrs[…] = …` are accepted with `W = ∅` (end-to-end form of AUDIT-13). | B `df.index.name='n1'`, edited to `'n2'`; C prints it | C `n1`, fresh `n2`. | See AUDIT-13: diff the index/columns metadata and `attrs`. |

Minor: `_process_diagnostic_magic` (`flowbook_kernel.py:1794`) also matches `%diagnostics…`.

**Verified correct by this agent:**
- Reads tracked: `globals()[…]`, `eval`/`exec`, `vars()`/`locals()`, `%time`/`%%time`, functions, lambdas,
  comprehensions, class bodies, default args, `get_ipython().user_ns`, `f_globals`.
- Writes tracked: `global` in functions, walrus in comprehensions, `exec`, `globals().update`, `push`, `run_cell`,
  `%%capture`, `x = !cmd`.

## 8. Documentation, tests, packaging and CI

- **D1 — The formal spec the code points to is missing.**
  - `FORMAL_DEVELOPMENT.md`, `CONFLICT_RELATION.md`, `analysis.md` and `main.tex` are referenced about 55
    times in `flowbook/` (32 in `reproducibility_enforcer.py` alone), and by `CLAUDE.md` and the `sync-spec`
    skill, but none exists in the repo.
  - `CLAUDE.md` also lists `MCP_ARCHITECTURE.md` and `FRONTEND_TESTING.md`, which are missing too.
  - `CLAUDE.md` says the MCP server has both "32 tools" and "26 tools"; 32 is correct.
- **D2 — Naming and figure numbering are out of sync with the paper.**
  - The predicate names differ (see AUDIT-24).
  - `test_paper_examples.py` calls the predicate figure "Figure 5", the staleness figure "Figure 6" and the
    element-wise figure "Figure 4", and uses a "Healthcare" motivating example. The paper's Figures 3, 4 and 5
    and its air-quality example are different.
- **D3 — The primer's NoWriteAfterRead example** (`REPRODUCIBILITY_PRIMER.md:94-96`) uses
  `df = df.fillna(0)`, which itself violates NoReadAndWrite. That makes it a confusing example for the AI fixer.
- **D4 — Paper-example unit tests use hand-written tracking that the real tracker does not produce.**
  `TestFigure4_ElementWiseMutation` passes because it injects a column *read* for `df.loc[0,'x']=99`. The real
  kernel records only a column write and accepts the cell (AUDIT-4).
  - The audit suite's real-kernel tests avoid this. I suggest converting the paper-figure tests to the
    `Session` harness.
  - The existing `assert_output_consistent` helper runs the fresh notebook in *dict insertion order*, not
    `s.order`, so it cannot test reorderings. The audit tests work around this.
- **D5 — CI runs only `test_litmus.py` and `test_paper_examples.py`** (`.github/workflows/build.yml`). The
  ~4,400 other Python tests, the real-kernel conformance suite and Jest are not run in CI.
- **D6 — The `mcp` extra is unpinned.** With `mcp` 2.x, `from mcp.server.fastmcp import FastMCP` fails, and 5 MCP
  test modules error at import. Pin `mcp<2` (or port the code).
- **D7 — The full suite has flaky timing tests.**
  - `test_cudf_checkpoint_inflation.py` (2 tests) and
    `test_session_integration.py::TestLargeOutputTruncationAndPaging` fail under parallel load and pass alone.
  - The timer writes `flowbook-times.json` into the cwd from every process; concurrent writes corrupt it
    ("could not load timings file … Extra data").
- **D8 — Full VFS mode is on by default.** Files written by a notebook go to an overlay and reach disk only
  after `%commit_files`. This is a surprising user-facing semantic, and the paper does not mention it (§4.5
  only mentions checkpoint and rollback).
- **D9 — Lean proofs.** They contain no `sorry`, `admit` or `axiom`, and they model the paper faithfully,
  including move = delete + insert and the all-cells predicates. I could not build them here, because the
  Lean toolchain download host is blocked in this sandbox. Several items above (AUDIT-1, 2, 3, 12) are places
  where the implementation does not follow the verified model.

## 9. Baseline test results (before the new tests)
- `pytest flowbook -n 4`: 4444 passed, 111 skipped, 6 xfailed. The 2 failures are the flaky ones in D7, and
  the 5 import errors are the MCP modules in D6. After pinning `mcp<2`, the MCP suite passes (236).
- `test_conformance_realkernel.py`: 15 passed, 6 xfailed. Jest: 139 passed.
