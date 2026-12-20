/**
 * Paper-conformance audit: frontend regression tests (see AUDIT_REPORT.md).
 * Tests marked it.failing encode the correct behavior and fail today; Jest
 * reports them as errors once they start passing, so drop `.failing` with the fix.
 */
/**
 * Frontend repros (audit agent "frontend"). Each test asserts the CORRECT
 * behaviour, so it fails today.
 */
import { YNotebook } from '@jupyter/ydoc';
import { ReproducibilityExecutionHookManager } from '../executionhook';
import { StalenessManager } from '../stalenessmanager';
import {
  FakeCell,
  FakeComm,
  FakeExecutionSignals,
  FakeHighlighter,
  FakeKernel,
  FakePanel,
  FakeTracker,
  asHighlighter,
  asSignals,
  asTracker,
  asPanel
} from './testutils';

beforeEach(() => jest.useFakeTimers());
afterEach(() => jest.useRealTimers());

function setup() {
  const tracker = new FakeTracker();
  const highlighter = new FakeHighlighter();
  const signals = new FakeExecutionSignals();
  const hook = new ReproducibilityExecutionHookManager(
    asTracker(tracker),
    asHighlighter(highlighter),
    asSignals(signals)
  );
  const panel = new FakePanel('a.ipynb');
  const a = panel.addCell('A', 'code', 'x = 1');
  const b = panel.addCell('B', 'code', 'print(x)');
  tracker.setCurrent(panel);
  const comm = (panel.kernel as FakeKernel).comms[0];
  return { tracker, highlighter, signals, hook, panel, a, b, comm };
}
const edits = (c: FakeComm) =>
  (c.sent as any[]).filter(m => m.type === 'cell_edited');

describe('real @jupyter/ydoc move semantics', () => {
  it('moveCell replaces the cell shared model but keeps the id', () => {
    const nb = new YNotebook();
    nb.insertCell(0, { cell_type: 'code', id: 'A', source: 'x = 1' } as any);
    nb.insertCell(1, { cell_type: 'code', id: 'B', source: 'print(x)' } as any);
    const before = nb.getCell(0);
    nb.moveCell(0, 1);
    const after = nb.getCell(1);
    expect(after.id).toBe('A');
    // This documents the JupyterLab behaviour the hook must cope with:
    expect(after).not.toBe(before);
  });
});

describe('edit listener after a cell move (move = delete + insert of a NEW model)', () => {
  // AUDIT-F1 (fixed in Phase 5)
  it('still reports edits to a moved, previously executed cell', () => {
    const s = setup();
    s.signals.executed.emit({ notebook: s.panel.content, cell: s.a });
    // Simulate JupyterLab moveCell: remove widget A, insert a fresh widget
    // with the same id (new sharedModel), emit remove + add.
    s.panel.content.widgets.splice(0, 1);
    s.panel.content.model.cells.changed.emit({ type: 'remove' });
    const moved = new FakeCell('A', 'code', 'x = 1');
    s.panel.content.widgets.push(moved);
    s.panel.content.model.cells.changed.emit({ type: 'add' });
    moved.model.sharedModel.setSource('x = 2');
    jest.advanceTimersByTime(1500);
    expect(edits(s.comm).map(m => m.cell_id)).toEqual(['A']);
  });
});

describe('kernel restart', () => {
  // AUDIT-F4 (fixed in Phase 5)
  it('re-syncs cell order/staleness after the comm reconnects', () => {
    const s = setup();
    s.comm.sent.length = 0;
    s.panel.sessionContext.setStatus('restarting');
    s.panel.sessionContext.setStatus('idle');
    const newComm = (s.panel.kernel as FakeKernel).lastComm;
    const types = (newComm.sent as any[]).map(m => m.type);
    // After a restart every cell is STALE in the kernel; the frontend must
    // ask (notebook_structure + sync) or it shows the notebook as clean.
    expect(types).toEqual(
      expect.arrayContaining(['notebook_structure', 'sync'])
    );
  });

  // AUDIT-F4 (fixed in Phase 5)
  it('StalenessManager does not report cells clean after restart', () => {
    const panel = new FakePanel('a.ipynb');
    const sm = new StalenessManager(asPanel(panel));
    sm.updateFromMetadata({ stale_cells: ['B'] } as any);
    panel.sessionContext.setStatus('restarting');
    // Correct: unknown / all stale. Today: empty set => everything "clean".
    expect(sm.staleCells.size).toBeGreaterThan(0);
  });
});

describe('single comm shared by all notebooks', () => {
  function two() {
    const tracker = new FakeTracker();
    const highlighter = new FakeHighlighter();
    const signals = new FakeExecutionSignals();
    const hook = new ReproducibilityExecutionHookManager(
      asTracker(tracker),
      asHighlighter(highlighter),
      asSignals(signals)
    );
    const p1 = new FakePanel('one.ipynb', new FakeKernel());
    const a1 = p1.addCell('A1', 'code', 'x = 1');
    const p2 = new FakePanel('two.ipynb', new FakeKernel());
    p2.addCell('A2', 'code', 'y = 1');
    tracker.setCurrent(p1);
    return { tracker, signals, hook, p1, a1, p2 };
  }

  // AUDIT-F2 (fixed in Phase 5)
  it('an edit made just before switching tabs reaches the edited notebook kernel', () => {
    const s = two();
    s.signals.executed.emit({ notebook: s.p1.content, cell: s.a1 });
    s.a1.model.sharedModel.setSource('x = 2');
    s.tracker.setCurrent(s.p2); // user switches tabs within the 1 s debounce
    jest.advanceTimersByTime(1500);
    const k1 = s.p1.kernel as FakeKernel;
    const k2 = s.p2.kernel as FakeKernel;
    const k1Edits = k1.comms.flatMap(c => edits(c));
    const k2Edits = k2.comms.flatMap(c => edits(c));
    expect(k2Edits).toEqual([]); // must not go to the other notebook's kernel
    expect(k1Edits.map(m => m.cell_id)).toEqual(['A1']);
  });

  // AUDIT-F2 (fixed in Phase 5)
  it('a structural change in a background notebook is not sent to the foreground kernel', () => {
    const s = two();
    s.tracker.setCurrent(s.p2);
    // e.g. MCP inserts a cell into one.ipynb via Y.js while two.ipynb is focused
    s.p1.addCell('B1', 'code', 'z = 3');
    s.p1.content.model.cells.changed.emit({ type: 'add' });
    const k2 = s.p2.kernel as FakeKernel;
    const sentToK2 = k2.comms
      .flatMap(c => c.sent as any[])
      .filter(m => m.type === 'notebook_structure');
    expect(sentToK2.map(m => m.cell_order)).not.toContainEqual(['A1', 'B1']);
  });
});

describe('page reload / reconnect to a running kernel', () => {
  // AUDIT-F3 (fixed in Phase 5)
  it('reports edits to cells the kernel already ran before the reload', () => {
    const s = setup(); // fresh hook = freshly reloaded page; kernel already ran A and B
    // Initial sync reply from the kernel (cell_id "" — not per-cell):
    s.comm.deliver({
      type: 'metadata',
      cell_id: '',
      execution_seq: 2,
      read_locs: [],
      write_locs: [],
      changed_locs: [],
      stale_cells: [],
      cell_order: ['A', 'B']
    });
    s.a.model.sharedModel.setSource('x = 2'); // user edits A, does not run it
    jest.advanceTimersByTime(1500);
    expect(edits(s.comm).map(m => m.cell_id)).toEqual(['A']);
  });
});

describe('emptied cells', () => {
  // AUDIT-F5 (fixed in Phase 5)
  it('running an emptied cell the kernel ran before reaches the kernel', () => {
    const s = setup();
    s.a.model.setMetadata('flowbook', { cell_id: 'A' });
    s.a.model.sharedModel.setSource('   ');
    s.signals.executionScheduled.emit({ notebook: s.panel.content, cell: s.a });
    const k = s.panel.kernel as FakeKernel;
    expect(k.executes).toEqual([{ code: '', metadata: { cellId: 'A' } }]);
  });

  it('an empty cell the kernel never ran is not sent', () => {
    const s = setup();
    s.b.model.sharedModel.setSource('');
    s.signals.executionScheduled.emit({ notebook: s.panel.content, cell: s.b });
    expect((s.panel.kernel as FakeKernel).executes).toEqual([]);
  });
});
