"""Paper-audit regression tests: read/write-set capture (AUDIT_REPORT.md section 7, T1-T10).

Each test asserts the behavior the paper requires (all CLEAN => output consistent,
section 4.1-4.2). Tests the implementation gets wrong today are strict xfails, so a fix
turns them into XPASS failures and the marker can be removed.
"""
import os
import queue

import pytest

from flowbook.kernel.tests.test_conformance_realkernel import Session, _normalize, TIMEOUT

DF = "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})"


class S(Session):
    """Session that also records read_locs per cell."""

    def __init__(self, cells):
        super().__init__(cells)
        self.read_locs = {}

    def run(self, cid, source=None):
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
                out.append(f"<{c['ename']}: {c['evalue'][:80]}>\n")
            elif t == "flowbook_update":
                fb = c.get("flowbook", {})
                if fb.get("type") == "metadata":
                    self.stale = list(fb.get("stale_cells", []))
                    self.write_locs[cid] = fb.get("write_locs", [])
                    self.read_locs[cid] = fb.get("read_locs", [])
                    viol += [e.get("error_type") for e in fb.get("errors", [])]
                elif fb.get("type") == "violation":
                    viol.append(fb.get("predicate"))
            elif t == "status" and c["execution_state"] == "idle":
                break
        self.outputs[cid] = _normalize("".join(out))
        self.violations[cid] = sorted({v for v in viol if v})
        return self.outputs[cid]


@pytest.fixture
def nb():
    made = []

    def make(cells):
        s = S(cells)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def fresh(make, s):
    f = make({k: s.cells[k] for k in s.order})
    for c in f.order:
        f.run(c)
    return f.outputs


def assert_sound(make, s):
    """All clean => every output equals a fresh top-to-bottom run."""
    if s.stale == [] and set(s.outputs) >= set(s.order):
        assert {k: s.outputs[k] for k in s.order} == fresh(make, s)


def scenario(make, cells, edits):
    s = make(cells)
    for c in s.order:
        s.run(c)
    for cid, src in edits:
        s.run(cid, src)
    return s


# ---------------------------------------------------------------------------
# 1. Column reads through derived DataFrames / unlisted methods are dropped
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="T1: column reads through derived frames/unlisted methods are dropped")
@pytest.mark.parametrize("reader", [
    "print(df[df['b'] > 0]['a'].tolist())",          # boolean-mask selection
    "print(df.groupby('b').sum())",                  # groupby aggregation
    "print(df.pipe(lambda d: d['a'].tolist()))",     # pipe passes a shallow copy
    "print(df.sort_values('b')['a'].tolist())",
    "print(df.loc[0].tolist())",                     # row access
    "print(df.to_csv())",
    "print(df.merge(df, on='b')['a_x'].tolist())",
    "d = df\nprint(d['a'].tolist())",                # in-cell alias
])
def test_column_read_is_tracked_for_forward_staleness(nb, reader):
    s = scenario(nb, {"A": DF, "B": "df['a'] = df['b'] * 1", "C": reader},
                 [("B", "df['a'] = df['b'] * 2")])
    assert "C" in s.stale, f"C reads column a but stayed clean; R_C={s.read_locs['C']}"
    assert_sound(nb, s)


@pytest.mark.xfail(strict=True, reason="T2: whole-frame reads do not read Cols(df)")
def test_whole_frame_read_blocks_later_column_add(nb):
    # print(df) reads the column set; adding a column below must violate NoWriteBelowRead
    s = scenario(nb, {"A": DF, "B": "print(df)", "C": "df['c'] = 9"}, [])
    assert s.violations["C"], "C added a column that B (print(df)) observed, but was accepted"


# ---------------------------------------------------------------------------
# 2. Spurious column reads -> false rejections
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="T3: apply/eval/query record every column as read")
@pytest.mark.parametrize("writer", [
    "df['c'] = df.apply(lambda r: r['a'] + r['b'], axis=1)",
    "df['c'] = df.eval('a + b')",
    "df['c'] = df.query('a > 0')['b']",
])
def test_rerun_of_unchanged_column_writer_is_accepted(nb, writer):
    s = scenario(nb, {"A": DF, "B": writer}, [])
    assert s.violations["B"] == []
    s.run("B")  # rerun unchanged: it does not depend on the column it writes
    assert s.violations["B"] == [], f"rerun rejected: R_B={s.read_locs['B']}"


@pytest.mark.xfail(strict=True, reason="T3: attribute/eval column assignment recorded as a read")
@pytest.mark.parametrize("writer", ["df.a = 5", "df.eval('a = b * 2', inplace=True)"])
def test_column_assignment_spellings_accepted_like_setitem(nb, writer):
    s = scenario(nb, {"A": DF, "B": writer}, [])
    assert s.violations["B"] == [], "equivalent of df['a'] = ... rejected"


# ---------------------------------------------------------------------------
# 3. Variable reads/writes that escape TrackingDict
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="T4: failed lookups and membership tests are not reads")
@pytest.mark.parametrize("reader", [
    "try:\n    print(x)\nexcept NameError:\n    print('undefined')",   # failed lookup
    "print('x' in globals())",
    "print('x' in dir())",
])
def test_lookup_of_absent_name_is_a_read(nb, reader):
    s = scenario(nb, {"A": "y = 0", "B": reader}, [("A", "x = 1")])
    assert "B" in s.stale
    assert_sound(nb, s)


@pytest.mark.xfail(strict=True, reason="T5: IPython output variables are untracked")
def test_underscore_read_tracked(nb):
    s = scenario(nb, {"A": "5", "B": "print(_ + 1)"}, [("A", "7")])
    assert "B" in s.stale
    assert_sound(nb, s)


@pytest.mark.xfail(strict=True, reason="T6: __main__ attribute access bypasses TrackingDict")
def test_main_module_read_tracked(nb):
    s = scenario(nb, {"A": "x = 1", "B": "import __main__\nprint(__main__.x)"}, [("A", "x = 2")])
    assert "B" in s.stale
    assert_sound(nb, s)


@pytest.mark.xfail(strict=True, reason="T6: __main__ attribute access bypasses TrackingDict")
def test_main_module_write_tracked(nb):
    s = scenario(nb, {"A": "x = 0", "B": "import __main__\n__main__.x = 1", "C": "print(x)"},
                 [("B", "import __main__\n__main__.x = 2")])
    assert "C" in s.stale
    assert_sound(nb, s)


@pytest.mark.xfail(strict=True, reason="T7: var_expand suspends tracking for all magics")
def test_var_expansion_in_magic_args_is_a_read(nb):
    s = scenario(nb, {"A": "x = 1", "B": "%env FB_V={x}\nimport os\nprint(os.environ['FB_V'])"},
                 [("A", "x = 2")])
    assert "B" in s.stale
    assert_sound(nb, s)


# ---------------------------------------------------------------------------
# 4. "State-free" magics that read or change state
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="T8: state-free magics are marked CLEAN with R=W=empty")
def test_whos_output_depends_on_namespace(nb):
    s = scenario(nb, {"A": "x = 1", "B": "%whos"}, [("A", "x = 2")])
    assert "B" in s.stale
    assert_sound(nb, s)


@pytest.mark.xfail(strict=True, reason="T8: state-free magics are marked CLEAN with R=W=empty")
def test_precision_magic_changes_later_output(nb):
    s = scenario(nb, {"A": "%precision 2", "B": "3.14159"}, [("A", "%precision 4")])
    assert "B" in s.stale
    assert_sound(nb, s)


@pytest.mark.xfail(strict=True, reason="T9: %%bash file effects are untracked and unwarned")
def test_bash_cell_magic_file_write_tracked(nb, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # kernel inherits cwd, so the file is inside the tracked tree
    f = "repro_bash.txt"
    s = scenario(nb, {"A": f"%%bash\necho hello > {f}", "B": f"print(open({f!r}).read())"},
                 [("A", f"%%bash\necho bye > {f}")])
    assert "B" in s.stale
    assert_sound(nb, s)


# ---------------------------------------------------------------------------
# 5. DataFrame metadata mutations / provenance leak
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="T10: index.name/attrs mutation accepted with W=empty")
@pytest.mark.parametrize("w1,w2,reader", [
    ("df.index.name = 'n1'", "df.index.name = 'n2'", "print(df.index.name)"),
    ("df.attrs['unit'] = 'cm'", "df.attrs['unit'] = 'mm'", "print(df.attrs.get('unit'))"),
])
def test_dataframe_metadata_mutation_detected(nb, w1, w2, reader):
    s = scenario(nb, {"A": DF, "B": w1, "C": reader}, [("B", w2)])
    # Either rejected as an invalid mutation (paper §4.1) or C made stale.
    assert s.violations["B"] or "C" in s.stale
    assert_sound(nb, s)


# T11 (provenance in attrs) is covered by test_paper_audit_checkpoint.py (AUDIT-19);
# T12 (rejected edited cell reported clean) by test_paper_audit_realkernel.py (AUDIT-9).
