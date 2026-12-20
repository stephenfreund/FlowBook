"""
Real-kernel conformance suite for FlowBook's guarantee.

Each test drives a real ``flowbook_kernel`` (started with this interpreter)
through an interactive sequence of cell executions, exactly as a frontend or
the MCP server would (FlowbookKernelClient: cell_id + cell order per execute,
``cell_edited`` on edits). It checks, per state category:

  (i)   an illegal mutation is reported and the execution rejected;
  (ii)  rollback restores the previous state;
  (iii) the guarantee itself: whenever FlowBook reports every cell clean,
        every cell's last output equals its output in a fresh top-to-bottom
        run of the notebook (output consistency).

Known limitations are strict xfails (they flag the day they start passing):
mutable class attributes are not checkpointed, and %diagnostic cells may
change state that other cells read (excluded from the guarantee, paper §4.6).
State outside the notebook namespace (library-global settings, global RNGs,
imported modules' globals) is a stated limitation and also a strict xfail.
"""

import os
import queue
import shutil
import sys
import tempfile
import textwrap

import pytest
from jupyter_client import KernelManager

from flowbook.kernel.flowbook_client import FlowbookKernelClient

TIMEOUT = 120


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

def _normalize(text):
    """Drop timing lines printed by %time / %timeit (they differ run to run)."""
    keep = [ln for ln in text.strip().split("\n")
            if not ln.startswith(("CPU times:", "Wall time:"))
            and " per loop (mean " not in ln]
    return "\n".join(keep).strip()


class Session:
    """One FlowBook kernel plus what it reported for each cell."""

    def __init__(self, cells):
        self.cells = dict(cells)              # cell_id -> current source
        self.order = list(self.cells)
        self.outputs = {}                     # cell_id -> last output text
        self.violations = {}                  # cell_id -> violations of last run
        self.stale = None                     # last reported stale cells
        self.write_locs = {}
        # IPC transport: jupyter_client's TCP mode picks free ports and the
        # kernel binds them later, so under pytest-xdist another worker can
        # take one in between (seen as a hang in a zmq send). IPC sockets are
        # files in a private directory; retry a failed start anyway.
        for attempt in range(3):
            ipc_dir = tempfile.mkdtemp(prefix="fbk-")
            km = KernelManager(kernel_name="flowbook_kernel", transport="ipc",
                               ip=os.path.join(ipc_dir, "k"))
            km.kernel_spec.argv[0] = sys.executable
            km.client_class = "flowbook.kernel.flowbook_client.FlowbookKernelClient"
            km.start_kernel(env={**os.environ, "PYDEVD_DISABLE_FILE_VALIDATION": "1"})
            kc = km.client()
            kc.start_channels()
            try:
                kc.wait_for_ready(timeout=TIMEOUT)
                break
            except RuntimeError:
                kc.stop_channels()
                km.shutdown_kernel(now=True)
                if attempt == 2:
                    raise
        assert isinstance(kc, FlowbookKernelClient)
        self.km, self.kc, self._ipc_dir = km, kc, ipc_dir

    def close(self, graceful=False):
        """Stop the kernel. ``graceful=True`` sends a shutdown_request, so the
        kernel's ``do_shutdown`` runs (timings flush, VFS teardown)."""
        self.kc.stop_channels()
        self.km.shutdown_kernel(now=not graceful)
        shutil.rmtree(self._ipc_dir, ignore_errors=True)

    def set_order(self, order):
        """Reorder/delete cells: cells not in ``order`` are dropped (as a
        frontend delete), and ``self.cells`` is rebuilt in document order."""
        order = list(order)
        for cid in list(self.cells):
            if cid not in order:
                del self.cells[cid]
                self.outputs.pop(cid, None)
                self.violations.pop(cid, None)
        self.cells = {cid: self.cells[cid] for cid in order}
        self.order = order
        self.kc.set_cell_order(self.order)
        self._drain()

    def run(self, cid, source=None):
        """Execute cell ``cid`` (optionally after editing it to ``source``)."""
        if source is not None and source != self.cells[cid]:
            self.cells[cid] = source
            if cid in self.outputs:
                self.kc.send_flowbook_command({"type": "cell_edited", "cell_id": cid})
                self._drain()
        self.kc.set_cell_order(self.order)
        msg_id = self.kc.execute(self.cells[cid], cell_id=cid)
        out, viol = [], []
        while True:
            msg = self.kc.get_iopub_msg(timeout=TIMEOUT)
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            t, c = msg["msg_type"], msg["content"]
            if t == "stream" and c.get("name") == "stdout":
                out.append(c["text"])
            elif t == "execute_result":
                out.append(c["data"].get("text/plain", "") + "\n")
            elif t == "error":
                out.append(f"<{c['ename']}>\n")
            elif t == "flowbook_update":
                fb = c.get("flowbook", {})
                if fb.get("type") == "metadata":
                    self.stale = list(fb.get("stale_cells", []))
                    self.write_locs[cid] = fb.get("write_locs", [])
                    viol += [e.get("error_type") for e in fb.get("errors", [])]
                elif fb.get("type") == "violation":
                    viol.append(fb.get("predicate"))
            elif t == "status" and c["execution_state"] == "idle":
                break
        self.outputs[cid] = _normalize("".join(out))
        self.violations[cid] = sorted({v for v in viol if v})
        return self.outputs[cid]

    def _drain(self):
        try:
            while True:
                self.kc.get_iopub_msg(timeout=1)
        except queue.Empty:
            pass

    def all_clean(self):
        return self.stale == [] and set(self.order) <= set(self.outputs)


@pytest.fixture
def notebook():
    sessions = []

    def make(cells):
        s = Session(cells)
        sessions.append(s)
        return s

    yield make
    for s in sessions:
        s.close()


def fresh_outputs(make, cells, order=None):
    """Outputs of a fresh top-to-bottom run, in ``order`` (default: dict order)."""
    order = list(cells) if order is None else list(order)
    s = make({cid: cells[cid] for cid in order})
    for cid in s.order:
        s.run(cid)
    return s.outputs


def assert_output_consistent(make, s):
    """The guarantee: all clean => outputs equal a fresh top-to-bottom run
    of the notebook in its current document order (``s.order``)."""
    assert s.all_clean(), f"not all clean: stale={s.stale}"
    fresh = fresh_outputs(make, s.cells, s.order)
    assert {k: s.outputs[k] for k in s.order} == fresh


def rejected(s, cid):
    return bool(s.violations.get(cid))


# ---------------------------------------------------------------------------
# Lists, sets, dicts, arrays, frames: mutation of earlier-allocated state
# ---------------------------------------------------------------------------

def test_list_mutation_in_later_cell_rejected_and_rolled_back(notebook):
    s = notebook({"A": "x = list(range(2000))", "B": "print(x[0])",
                  "C": "def f(l):\n    l[0] = -999\nf(x)"})
    s.run("A"); s.run("B"); s.run("C")
    assert rejected(s, "C")
    assert s.run("B") == "0"                       # rolled back


@pytest.mark.parametrize("container,read,mutate", [
    ("x = list(range(2000))", "print(x[0])", "def f(l):\n    l[0] = -999\nf(x)"),
    ("x = set(range(2000))", "print(len(x), 5 in x)", "def f(s):\n    s.discard(5); s.add(10**9)\nf(x)"),
    ("x = {i: i for i in range(2000)}", "print(x[3])", "def f(d):\n    d[3] = -3\nf(x)"),
], ids=["list", "set", "dict"])
def test_same_cell_rerun_mutation_rejected(notebook, container, read, mutate):
    """A cell edited and rerun right after itself (the container-cache case)."""
    s = notebook({"A": container, "B": read, "C": "print(len(x))"})
    s.run("A"); first = s.run("B"); s.run("C")
    s.run("C", mutate)                              # edit C, rerun immediately
    assert rejected(s, "C")
    assert s.run("B") == first


def test_numpy_element_write_rejected_and_rolled_back(notebook):
    s = notebook({"A": "import numpy as np\narr = np.arange(3_000_000, dtype=float)",
                  "B": "print(arr[0])", "C": "arr[0] = -1.0"})
    s.run("A"); s.run("B"); s.run("C")
    assert rejected(s, "C")
    assert s.run("B") == "0.0"


def test_dataframe_inplace_column_update_rejected_and_rolled_back(notebook):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2, 3]})",
                  "B": "print(df['a'].sum())", "C": "df.loc[0, 'a'] = 100"})
    s.run("A"); s.run("B"); s.run("C")
    assert rejected(s, "C")
    assert s.run("B") == "6"


def test_clean_notebook_is_output_consistent(notebook):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2, 3]})",
                  "B": "df2 = df.assign(b=df['a'] * 2)",
                  "C": "print(df2['b'].tolist())"})
    for cid in ["A", "B", "C", "C", "B", "C"]:
        s.run(cid)
    assert_output_consistent(notebook, s)


# ---------------------------------------------------------------------------
# Magic-only cells
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("magic", [
    "%time x.append(99)",
    "%timeit -n1 -r1 x.append(99)",
    "%run -i {script}",
], ids=["time", "timeit", "run-i"])
def test_state_changing_magic_rejected_and_rolled_back(notebook, tmp_path, magic):
    script = tmp_path / "mut.py"
    script.write_text("x.append(7)\n")
    s = notebook({"A": "x = [1, 2, 3]", "B": "print(x)", "M": magic.format(script=script)})
    s.run("A"); s.run("B"); s.run("M")
    assert rejected(s, "M")
    assert s.run("B") == "[1, 2, 3]"


def test_magic_binding_is_tracked_as_write(notebook):
    s = notebook({"A": "x = [1, 2, 3]", "N": "%time y = len(x)", "B": "print(y)"})
    s.run("A"); s.run("N"); s.run("B")
    assert not rejected(s, "N")
    assert {"type": "var", "name": "y"} in [
        {k: v for k, v in w.items() if k in ("type", "name")} for w in s.write_locs["N"]
    ]
    assert_output_consistent(notebook, s)


def test_state_free_magic_stays_untracked(notebook):
    s = notebook({"A": "x = 1", "P": "%matplotlib inline\n%config InlineBackend.figure_format = 'png'",
                  "Q": "%flowbook_stale", "B": "print(x)"})
    for cid in ["A", "P", "Q", "B"]:
        s.run(cid)
    assert s.write_locs["P"] == [] and not rejected(s, "P")
    assert not rejected(s, "Q")


# ---------------------------------------------------------------------------
# Documented exclusions and limitations (strict xfail)
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="limitation: mutable class attributes are not checkpointed")
def test_class_attribute_mutation(notebook):
    s = notebook({"A": "class Config:\n    threshold = 0", "B": "print(Config.threshold)",
                  "C": "Config.threshold = 1"})
    s.run("A"); s.run("B"); s.run("C"); s.run("B")
    assert rejected(s, "C") or not s.all_clean()
    if s.all_clean():
        assert_output_consistent(notebook, s)


@pytest.mark.xfail(strict=True, reason="exclusion (paper §4.6): %diagnostic cells are untracked "
                                       "and may change state other cells read")
def test_diagnostic_cell_mutation(notebook):
    s = notebook({"A": "x = [1, 2, 3]", "B": "print(x)", "D": "%diagnostic\nx.append(99)"})
    s.run("A"); s.run("B"); s.run("D"); s.run("B")
    assert_output_consistent(notebook, s)


# ---------------------------------------------------------------------------
# State outside the notebook namespace (stated limitations, strict xfail)
# ---------------------------------------------------------------------------
# Each scenario runs A, B, C, B. FlowBook accepts every step and ends
# all-clean, yet the outputs differ from a fresh run: the state lives outside
# what FlowBook checkpoints (library-global settings, global RNGs, imported
# modules' globals). These are stated assumptions, like class attributes.

LIMITATIONS = {
    "pandas-option": {
        "A": "import pandas as pd\npd.set_option('display.max_rows', 10)",
        "B": "print(pd.get_option('display.max_rows'))",
        "C": "pd.set_option('display.max_rows', 99)",
    },
    "numpy-global-rng": {
        "A": "import numpy as np\nnp.random.seed(0)",
        "B": "print(round(float(np.random.rand()), 6))",
        "C": "_ = np.random.rand()",
    },
    "random-module-rng": {
        "A": "import random\nrandom.seed(0)",
        "B": "print(random.random())",
        "C": "_ = random.random()",
    },
    "imported-module-global": {
        "A": "import probe_mod",
        "B": "print(probe_mod.VAL)",
        "C": "probe_mod.VAL = 1",
    },
}


def _run_abcb(notebook, tmp_path, monkeypatch, cells):
    (tmp_path / "probe_mod.py").write_text("VAL = 0\n")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    s = notebook(cells)
    for cid in ["A", "B", "C", "B"]:
        s.run(cid)
    return s


@pytest.mark.xfail(strict=True, reason="limitation: library-global settings, global RNGs and "
                                       "imported modules' globals are not checkpointed")
@pytest.mark.parametrize("name", sorted(LIMITATIONS))
def test_state_outside_namespace(notebook, tmp_path, monkeypatch, name):
    s = _run_abcb(notebook, tmp_path, monkeypatch, LIMITATIONS[name])
    if not s.all_clean() or any(rejected(s, c) for c in s.order):
        return                                   # FlowBook flagged it: guarantee not claimed
    assert_output_consistent(notebook, s)


# ---------------------------------------------------------------------------
# State held by notebook-defined functions (defaults, closure cells)
# ---------------------------------------------------------------------------
# Calling f() in B changes f's default list / closure cell without rebinding
# anything. FlowBook must reject B (unrecoverable mutation of f), so it never
# ends all-clean with B's output differing from a fresh run.

FUNCTION_STATE = {
    "mutable-default": {
        "A": "def f(acc=[]):\n    acc.append(1)\n    return len(acc)",
        "B": "print(f())",
        "C": "print('noop')",
    },
    "closure-item": {
        "A": "def make():\n    c = [0]\n    def inc():\n        c[0] += 1\n        return c[0]\n"
             "    return inc\ninc = make()",
        "B": "print(inc())",
        "C": "print('noop')",
    },
    "closure-nonlocal": {
        "A": "def make():\n    n = 0\n    def inc():\n        nonlocal n\n        n += 1\n"
             "        return n\n    return inc\ninc = make()",
        "B": "print(inc())",
        "C": "print('noop')",
    },
}


@pytest.mark.parametrize("name", sorted(FUNCTION_STATE))
def test_function_state_mutation(notebook, tmp_path, monkeypatch, name):
    s = _run_abcb(notebook, tmp_path, monkeypatch, FUNCTION_STATE[name])
    assert rejected(s, "B") or not s.all_clean()
    if s.all_clean():
        assert_output_consistent(notebook, s)


@pytest.mark.xfail(strict=True, reason="limitation: rollback restores the namespace by rebinding "
                                       "names to checkpoint copies; an object the rejected cell "
                                       "mutated in place keeps the mutation, and references held "
                                       "outside the namespace still see it")
def test_rollback_leaves_outside_reference_mutated(notebook, tmp_path, monkeypatch):
    (tmp_path / "probe_mod.py").write_text("REF = None\n")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    s = notebook({"A": "import probe_mod\nx = [1, 2]\nprobe_mod.REF = x",
                  "B": "print(x)",
                  "C": "x.append(3)",                  # NoWriteBelowRead: rejected, rolled back
                  "D": "print(probe_mod.REF)"})
    s.run("A"); s.run("B"); s.run("C")
    assert rejected(s, "C")
    assert s.run("B") == "[1, 2]"                      # the namespace binding is restored
    assert s.run("D") == "[1, 2]"                      # fails: the original object keeps the append


# ---------------------------------------------------------------------------
# Re-imports: rebinding a name to the identical module, class or function
# ---------------------------------------------------------------------------

REIMPORTS = {
    "class read in a function": ("from collections import OrderedDict",
                                 "def f():\n    return list(OrderedDict(a=1))\nprint(f())",
                                 "from collections import OrderedDict"),
    "class read at top level": ("from collections import OrderedDict", "print(list(OrderedDict(a=1)))",
                                "from collections import OrderedDict"),
    "function read in a function": ("from math import sqrt", "def g(v):\n    return sqrt(v)\nprint(g(4))",
                                    "from math import sqrt"),
    "module read in a function": ("import math", "def h(v):\n    return math.sqrt(v)\nprint(h(4))", "import math"),
    "sklearn class read in a function": ("from sklearn.preprocessing import LabelEncoder",
                                         "def enc(v):\n    return list(LabelEncoder().fit_transform(v))\nprint(enc(['a', 'b']))",
                                         "from sklearn.preprocessing import LabelEncoder"),
}


@pytest.mark.parametrize("name", sorted(REIMPORTS))
def test_reimport_after_a_reader_is_not_a_write(notebook, name):
    a, b, c = REIMPORTS[name]
    s = notebook({"A": a, "B": b, "C": c + "\nprint('c')"})
    s.run("A"); s.run("B"); s.run("C")
    assert not rejected(s, "C"), s.violations
    assert_output_consistent(notebook, s)


def test_import_rebinding_a_read_name_to_another_class_is_rejected(notebook):
    s = notebook({"A": "from collections import OrderedDict", "B": "print(OrderedDict.__name__)",
                  "C": "from collections import Counter as OrderedDict"})
    s.run("A"); s.run("B"); s.run("C")
    assert s.violations["C"] == ["no_write_after_read"]
