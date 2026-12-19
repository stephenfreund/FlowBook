/**
 * Type definitions for FlowBook kernel extension (reproducibility)
 */

/**
 * A typed read location from the ReadLoc grammar:
 *   Var(x) | Col(d, c) | Cols(d) | Rows(d) | File(p)
 *
 * The qualifier identifies the DataFrame:
 * - string: variable name (legacy, or when StableIdMap is not available)
 * - number: stable loc_id from StableIdMap (with var_name for display)
 *
 * When qualifier is a number (loc_id), var_name holds the variable name
 * used to access the object. Two locs with the same loc_id refer to the
 * same DataFrame even if accessed through different variable names (aliases).
 */
export interface IReadLoc {
  type: 'var' | 'col' | 'cols' | 'rows' | 'file';
  name: string;
  qualifier?: string | number;
  var_name?: string; // Present when qualifier is a loc_id (number)
}

/**
 * A typed write location from the WriteLoc grammar:
 *   Var(x) | Col(d, c) | Cols(d) | Rows(d) | File(p)
 *
 * Same qualifier semantics as IReadLoc.
 */
export interface IWriteLoc {
  type: 'var' | 'col' | 'cols' | 'rows' | 'file';
  name: string;
  qualifier?: string | number;
  var_name?: string; // Present when qualifier is a loc_id (number)
}

export interface IReproducibilityMetadata {
  cell_id: string;
  execution_seq: number;
  read_locs: IReadLoc[];
  write_locs: IWriteLoc[];
  changed_locs: IWriteLoc[];
  stale_cells: string[];
  cell_order: string[];
  structural_warnings?: string[];
  // Timing information (in milliseconds)
  execute_duration_ms?: number; // Total time in _do_execute_impl
  code_duration_ms?: number; // Time for _ipython_do_execute (user code)
  state_duration_ms?: number;
  check_duration_ms?: number;
  // Staleness reasons per cell: { cell_id: [reason, ...] }
  staleness_reasons?: { [cell_id: string]: IBackendStalenessReason[] };
  // Reproducibility errors (formal predicate violations)
  errors?: IReproducibilityError[];
}

/**
 * Reproducibility error from kernel (formal predicate violation).
 */
export interface IReproducibilityError {
  error_type: string;
  cell_id: string;
  locations: string[];
  message: string;
  accepted?: boolean;
  causer_cell?: string;
  detail?: Record<string, unknown>;
}

/**
 * Reason types from the formal model (§1.2).
 * Maps to ReasonType enum in flowbook/kernel/models.py
 *
 * Names align with formal predicates from [Inst-Run] specification:
 * - forward_stale: ForwardStale(R,W,i,j) - cell j>i reads/writes location that i wrote
 * - backward_stale: BackwardStale(W,W',i,j) - cell j<i was last writer of removed write
 * - no_read_before_write: ¬NoReadAboveWrite - reads location written by later cell
 * - no_write_after_read: ¬NoWriteBelowRead - wrote location read by earlier fresh cell
 */
export type BackendReasonType =
  | 'never_executed' // Cell has never been run
  | 'code_changed' // Cell source code was edited
  | 'forward_stale' // A variable this cell reads was modified by another cell (was input_changed)
  | 'write_overlap' // Cell writes to same location as earlier cell (no convergence)
  | 'backward_stale' // Another cell wrote to a variable this cell also writes (was write_conflict)
  | 'no_read_before_write' // Cell reads a value written by a later cell (was reads_from_later)
  | 'order_changed' // Cell order changed affecting data flow
  | 'no_write_after_read' // Cell wrote to location read by earlier cell (was backward_mutation)
  | 'no_read_and_write' // Cell reads and writes the same location (violation-derived)
  | 'write_before_read' // Cell reads a location no cell above writes (violation-derived)
  | 'unrecoverable_mutation' // Cell mutated state in place without rebinding (violation-derived)
  | 'stale_read' // Cell read a location whose last writer is stale (opt-in violation, FLOWBOOK_REJECT_STALE_READS)
  | 'execution_error' // Last run raised; state was rolled back
  | 'accepted_violation'; // A violation was accepted (continue_after_violation); not rerun consistent

/**
 * Frontend-computed reason types with human-readable formatting.
 * These are computed by executionhook.ts from kernel metadata.
 */
export type FrontendReasonType =
  | 'source_edited' // Source code was edited (mapped from code_changed)
  | 'variable_modified' // A variable was modified (mapped from input_changed)
  | 'writer_conflict' // This cell writes what another cell reads
  | 'unknown'; // Fallback for unclassified staleness

/**
 * Union of all reason types (backend + frontend).
 */
export type ReasonType = BackendReasonType | FrontendReasonType;

/**
 * Backend reason from kernel (as sent in staleness_reasons).
 * Minimal structure matching flowbook/kernel/models.py Reason dataclass.
 */
export interface IBackendStalenessReason {
  type: BackendReasonType;
  loc?: string; // Variable or location involved (e.g., "x", "df")
  cell_id?: string; // Cell that caused the staleness (actual ID, not @position)
}

/**
 * Frontend-computed reason with rich context for UI display.
 * Built from kernel metadata by executionhook.ts.
 */
export interface IFrontendStalenessReason {
  type: FrontendReasonType;
  causing_cell?: string; // actual cell ID
  variables?: string[];
  columns?: { [key: string]: string[] };
  message: string; // human-readable (@A notation)
}

/**
 * Union type for staleness reasons - can be either backend or frontend format.
 * Use type guards to distinguish:
 *   'message' in reason → IFrontendStalenessReason
 *   otherwise → IBackendStalenessReason
 */
export type IStalenessReason =
  | IBackendStalenessReason
  | IFrontendStalenessReason;

/**
 * Predicate types for formal predicate violations.
 * These match ErrorType enum in flowbook/kernel/models.py
 */
export const PREDICATE_TYPES = [
  'no_read_and_write', // Cell reads and writes same location
  'write_before_read', // Reads user var not written by earlier cell
  'no_read_before_write', // Forward contamination
  'no_write_after_read', // Backward mutation
  'unrecoverable_mutation', // In-place mutation the cell's writes do not cover
  'stale_read' // Read of a location whose last writer is stale (opt-in)
] as const;
export type PredicateType = (typeof PREDICATE_TYPES)[number];

/**
 * Unified predicate violation sent by kernel.
 *
 * All four formal predicates produce the same structure:
 * - NO_READ_AND_WRITE: Cell reads and writes same location
 * - WRITE_BEFORE_READ: Reads undefined variable
 * - NO_READ_BEFORE_WRITE: Forward contamination
 * - NO_WRITE_AFTER_READ: Backward mutation
 *
 * The `accepted` field indicates how the violation was handled:
 * - accepted=false: Rejected - execution rolled back
 * - accepted=true: Accepted (continue_after_violation) - execution continues
 * Both are shown as errors (red) in the UI.
 */
export interface IPredicateViolation {
  predicate: PredicateType;
  cell_id: string;
  locations: string[];
  message: string;
  accepted: boolean;
  causer_cell?: string;
  detail?: {
    structural_reads_detail?: { [key: string]: { [key: string]: string } };
    changes_detail?: string[];
  };
}

// ============================================================================
// Conflict Relation (▷) — TypeScript port of write_conflicts_read
// ============================================================================

/**
 * Get the display variable name from a qualifier.
 * If qualifier is a loc_id (number), use var_name. Otherwise use qualifier directly.
 */
function _displayQualifier(loc: {
  qualifier?: string | number;
  var_name?: string;
}): string | undefined {
  if (loc.var_name !== undefined) {
    return loc.var_name;
  }
  if (typeof loc.qualifier === 'string') {
    return loc.qualifier;
  }
  return undefined;
}

/**
 * Compare two DataFrame identifiers (qualifiers).
 * If both are numbers (loc_ids from StableIdMap), compare by identity.
 * Otherwise fall back to variable name comparison.
 */
function _sameDataframe(
  a: { qualifier?: string | number; var_name?: string },
  b: { qualifier?: string | number; var_name?: string }
): boolean {
  // Both have numeric qualifiers (loc_ids) → compare by object identity
  if (typeof a.qualifier === 'number' && typeof b.qualifier === 'number') {
    return a.qualifier === b.qualifier;
  }
  // Fall back to var name comparison
  const aName = _displayQualifier(a);
  const bName = _displayQualifier(b);
  return aName === bName;
}

/**
 * Does write `w` invalidate read `r`?
 *
 * This is the ▷ conflict relation — the single 5×5 function that determines
 * all staleness in the system. Port of Python write_conflicts_read().
 *
 * 5×5 matrix with no lookup tables:
 *
 *            Var(x')  Col(d',c')  Cols(d')  Rows(d')  File(p')
 * Var(x)      x=x'      —          —         —         —
 * Col(d,c)     —      d≡d'∧c=c'   d≡d'       —         —
 * Cols(d)      —        d≡d'       d≡d'       —         —
 * Rows(d)      —        d≡d'        —        d≡d'       —
 * File(p)      —         —          —         —        p=p'
 */
export function writeConflictsRead(w: IWriteLoc, r: IReadLoc): boolean {
  switch (w.type) {
    case 'var':
      // Var(x) only conflicts with Var(x) reads
      return r.type === 'var' && w.name === r.name;

    case 'col':
      // Col(d,c) conflicts with Col(d,c) and Cols(d)
      if (r.type === 'col') {
        return _sameDataframe(w, r) && w.name === r.name;
      }
      if (r.type === 'cols') {
        return _sameDataframe(w, r);
      }
      return false;

    case 'cols':
      // Cols(d) conflicts with Col(d,*) and Cols(d)
      if (r.type === 'col') {
        return _sameDataframe(w, r);
      }
      if (r.type === 'cols') {
        return _sameDataframe(w, r);
      }
      return false;

    case 'rows':
      // Rows(d) conflicts with Col(d,*) and Rows(d)
      if (r.type === 'col') {
        return _sameDataframe(w, r);
      }
      if (r.type === 'rows') {
        return _sameDataframe(w, r);
      }
      return false;

    case 'file':
      // File(*) (shell cell magic) conflicts with every file read
      return r.type === 'file' && (w.name === r.name || w.name === '*');

    default:
      return false;
  }
}

/**
 * Find all read locs from `rlocs` that are invalidated by any write in `wlocs`.
 * Returns the conflicting read locs.
 */
export function findConflictingReads(
  wlocs: IWriteLoc[],
  rlocs: IReadLoc[]
): IReadLoc[] {
  const result: IReadLoc[] = [];
  for (const r of rlocs) {
    for (const w of wlocs) {
      if (writeConflictsRead(w, r)) {
        result.push(r);
        break;
      }
    }
  }
  return result;
}

/**
 * Format a ReadLoc for display (e.g., "df.price", "x", "data.csv").
 */
export function formatReadLoc(loc: IReadLoc): string {
  const q = _displayQualifier(loc);
  if (q) {
    return `${q}.${loc.name}`;
  }
  return loc.name;
}

// ============================================================================
// Output metadata helpers — eliminate `as any` for cell output access
// ============================================================================

/**
 * FlowBook-specific metadata fields that may appear on cell outputs.
 *
 * These are set by the kernel (predicate_violation, ename) or by the
 * frontend notice managers (flowbook_staleness_notice, flowbook_violation_notice).
 */
export interface IFlowbookOutputMeta {
  flowbook_staleness_notice?: boolean;
  flowbook_violation_notice?: boolean;
  flowbook_rerun_warning_notice?: boolean;
  predicate_violation?: Record<string, unknown>;
  [key: string]: unknown;
}

/**
 * Extended output type with optional FlowBook metadata and error fields.
 *
 * JupyterLab's IOutput uses PartialJSONObject which doesn't know about
 * our custom metadata keys. This interface adds them so callers can avoid
 * `as any` when checking FlowBook-specific fields.
 */
export interface IFlowbookOutput {
  output_type: string;
  data?: Record<string, string>;
  metadata?: IFlowbookOutputMeta;
  ename?: string; // Present on error outputs
  [key: string]: unknown;
}

/**
 * Cast an IOutput (from toJSON()) to IFlowbookOutput for safe metadata access.
 */
export function asFlowbookOutput(out: unknown): IFlowbookOutput {
  return out as IFlowbookOutput;
}

// ============================================================================
// Post-run metadata settling
// ============================================================================

/**
 * Minimal structural view of a cell model — just enough to read metadata.
 * Matches ICellModel without importing @jupyterlab/cells here.
 */
export interface IMetadataReader {
  getMetadata: (key: string) => unknown;
}

/**
 * Wait until a cell's `flowbook` metadata reflects a new execution.
 *
 * The metadata is written asynchronously by the comm message handler, so
 * the shell reply awaited by `NotebookActions.run(...)` can resolve BEFORE
 * the metadata for that run lands — reading it immediately would return
 * the PREVIOUS run's errors. Callers capture the metadata before running
 * and poll here until it changes (different execution_seq, first
 * appearance, or new object identity) or the timeout elapses.
 *
 * Returns the freshest metadata observed — possibly still the stale one
 * if the timeout expired, or undefined if the cell has none.
 */
export async function waitForFlowbookMetadata(
  model: IMetadataReader,
  before: IReproducibilityMetadata | undefined,
  timeoutMs = 2000,
  intervalMs = 50
): Promise<IReproducibilityMetadata | undefined> {
  const read = (): IReproducibilityMetadata | undefined =>
    model.getMetadata('flowbook') as IReproducibilityMetadata | undefined;

  const isFresh = (current: IReproducibilityMetadata | undefined): boolean => {
    if (!current) {
      return false;
    }
    if (!before) {
      // Cell had no metadata before the run — any arrival is fresh.
      return true;
    }
    if (
      typeof current.execution_seq === 'number' &&
      typeof before.execution_seq === 'number'
    ) {
      // The kernel bumps execution_seq on every run; a changed seq means
      // this run's metadata has landed. (getMetadata may return a fresh
      // deep copy each call, so identity alone is not reliable.)
      return current.execution_seq !== before.execution_seq;
    }
    // Fallback when seq is unavailable: object identity.
    return current !== before;
  };

  const deadline = Date.now() + timeoutMs;
  let current = read();
  while (!isFresh(current) && Date.now() < deadline) {
    await new Promise<void>(resolve => setTimeout(resolve, intervalMs));
    current = read();
  }
  return current;
}

/**
 * Escape a string for interpolation into text/html outputs.
 *
 * Location names flow from user data (e.g. CSV column headers become
 * DataFrame column names), so anything interpolated into a trusted-cell
 * display_data HTML payload must be escaped first.
 */
export function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
