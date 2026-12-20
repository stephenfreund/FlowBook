"""
End-to-end harness for the rerun-consistency stress suite.

Every other enforcer test hands ``ReproducibilityEnforcer.check`` read/write
sets that the test author wrote down (or that an AST walk inferred). That
skips the parts of the system that actually decide what a cell read and
wrote: the ``TrackingDict`` namespace, the pandas column/structural
monkey-patches, the class-body rewriter, the pre-execution deep-copy
checkpoint, the checkpoint-vs-live diff, the alias index, and the rollback
path. This harness drives a real ``flowbook_kernel`` subprocess over ZMQ, so
a test states only *source code* and the expected verdict.

Usage (inside a test, via the ``nb`` fixture from ``conftest.py``)::

    nb.cells(a="x = 1", b="y = x + 1")
    nb.run("a").ok()
    r = nb.run("b").ok()
    assert "x" in r.reads and "y" in r.writes

    nb.cells(c="x = x + 1")          # appends c to the notebook
    nb.run("c").rejected("no_read_and_write")
    assert nb.value("x") == 1        # rolled back

Locations are rendered as short strings so assertions stay readable:

    var x            -> "x"
    col df['a']      -> "df.a"
    cols of df       -> "df.[cols]"
    rows of df       -> "df.[rows]"
    file path        -> "file:path"
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

REPO_ROOT = Path(__file__).resolve().parents[4]

KERNEL_NAME = "flowbook_kernel"
CLIENT_CLASS = "flowbook.kernel.flowbook_client.FlowbookKernelClient"
EXEC_TIMEOUT = float(os.environ.get("FLOWBOOK_STRESS_TIMEOUT", "60"))


# =============================================================================
# Location rendering
# =============================================================================


def loc_str(loc: Dict[str, Any]) -> str:
    """Render a metadata loc dict as a compact string (see module docstring)."""
    t = loc.get("type")
    name = loc.get("name")
    owner = loc.get("var_name") or loc.get("qualifier") or name
    if t == "var":
        return str(name)
    if t == "col":
        return f"{owner}.{name}"
    if t == "cols":
        return f"{owner}.[cols]"
    if t == "rows":
        return f"{owner}.[rows]"
    if t == "file":
        return f"file:{name}"
    return f"{t}:{owner}.{name}"


def var_names(locs: Set[str]) -> Set[str]:
    """Owning variable names of a set of rendered locations."""
    out = set()
    for s in locs:
        if s.startswith("file:"):
            continue
        out.add(s.split(".", 1)[0])
    return out


# =============================================================================
# Results
# =============================================================================


@dataclass
class CellResult:
    """Everything the kernel told us about one execution."""

    cell_id: str
    code: str
    status: str
    ename: Optional[str] = None
    evalue: Optional[str] = None
    violations: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Optional[Dict[str, Any]] = None
    stdout: str = ""
    stderr: str = ""
    result: Optional[str] = None

    # -- derived views -------------------------------------------------------

    @property
    def predicates(self) -> Set[str]:
        return {v["predicate"] for v in self.violations}

    @property
    def rejected_flag(self) -> bool:
        return self.status == "error" and self.ename == "ReproducibilityError"

    def _locs(self, key: str) -> Set[str]:
        if not self.metadata:
            return set()
        return {loc_str(d) for d in self.metadata.get(key, [])}

    @property
    def reads(self) -> Set[str]:
        return self._locs("read_locs")

    @property
    def writes(self) -> Set[str]:
        return self._locs("write_locs")

    @property
    def changed(self) -> Set[str]:
        return self._locs("changed_locs")

    @property
    def read_vars(self) -> Set[str]:
        return var_names(self.reads)

    @property
    def write_vars(self) -> Set[str]:
        return var_names(self.writes)

    @property
    def stale_after(self) -> List[str]:
        return list((self.metadata or {}).get("stale_cells", []))

    def violation_locs(self, predicate: Optional[str] = None) -> Set[str]:
        out: Set[str] = set()
        for v in self.violations:
            if predicate is None or v["predicate"] == predicate:
                out.update(v.get("locations", []))
        return out

    # -- fluent assertions ---------------------------------------------------

    def describe(self) -> str:
        return (
            f"cell {self.cell_id!r} status={self.status} ename={self.ename} "
            f"evalue={self.evalue!r}\n  code: {self.code!r}\n"
            f"  violations={[(v['predicate'], v.get('locations')) for v in self.violations]}\n"
            f"  reads={sorted(self.reads)} writes={sorted(self.writes)} "
            f"changed={sorted(self.changed)}\n  stderr={self.stderr[-500:]!r}"
        )

    def ok(self) -> "CellResult":
        """Assert the execution was accepted with no violations."""
        assert self.status == "ok" and not self.violations, (
            "expected accepted execution\n" + self.describe()
        )
        return self

    def rejected(self, *predicates: str) -> "CellResult":
        """Assert the execution was rejected, with at least these predicates."""
        assert self.rejected_flag, "expected ReproducibilityError rejection\n" + self.describe()
        missing = set(predicates) - self.predicates
        assert not missing, f"missing predicates {missing}\n" + self.describe()
        return self

    def rejected_any(self, *predicates: str) -> "CellResult":
        """Assert rejection with at least one of these predicates."""
        assert self.rejected_flag, "expected ReproducibilityError rejection\n" + self.describe()
        assert self.predicates & set(predicates), (
            f"expected one of {set(predicates)}\n" + self.describe()
        )
        return self

    def rejected_only(self, *predicates: str) -> "CellResult":
        """Assert rejection with exactly this set of predicates."""
        self.rejected(*predicates)
        assert self.predicates == set(predicates), (
            f"expected exactly {set(predicates)}\n" + self.describe()
        )
        return self

    def python_error(self, ename: Optional[str] = None) -> "CellResult":
        """Assert the user code itself raised (not a reproducibility rejection)."""
        assert self.status == "error" and self.ename != "ReproducibilityError", (
            "expected a Python exception\n" + self.describe()
        )
        if ename is not None:
            assert self.ename == ename, f"expected {ename}\n" + self.describe()
        return self

    def reads_include(self, *locs: str) -> "CellResult":
        missing = set(locs) - self.reads
        assert not missing, f"reads missing {missing}\n" + self.describe()
        return self

    def reads_exclude(self, *locs: str) -> "CellResult":
        extra = set(locs) & self.reads
        assert not extra, f"unexpected reads {extra}\n" + self.describe()
        return self

    def writes_include(self, *locs: str) -> "CellResult":
        missing = set(locs) - self.writes
        assert not missing, f"writes missing {missing}\n" + self.describe()
        return self

    def writes_exclude(self, *locs: str) -> "CellResult":
        extra = set(locs) & self.writes
        assert not extra, f"unexpected writes {extra}\n" + self.describe()
        return self


# =============================================================================
# Kernel lifecycle
# =============================================================================


class KernelHandle:
    """A started flowbook_kernel subprocess plus its blocking client."""

    def __init__(self, env_overrides: Optional[Dict[str, str]] = None):
        import tempfile

        from jupyter_client import KernelManager

        env = dict(os.environ)
        env.update(env_overrides or {})
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p
        )
        # Keep checkpoint/timer chatter out of the test output.
        self.km = KernelManager(kernel_name=KERNEL_NAME, client_class=CLIENT_CLASS)
        # A private working directory: the VFS tracks files under the
        # kernel's cwd, so file tests stay isolated from each other.
        self.workdir = tempfile.mkdtemp(prefix="flowbook_stress_")
        # FLOWBOOK_STRESS_KERNEL_LOG=<dir> keeps each kernel's output for debugging.
        log_dir = os.environ.get("FLOWBOOK_STRESS_KERNEL_LOG")
        sink = (open(os.path.join(log_dir, os.path.basename(self.workdir) + ".log"), "w")
                if log_dir else subprocess.DEVNULL)
        self.km.start_kernel(
            env=env,
            cwd=self.workdir,
            stdout=sink,
            stderr=subprocess.STDOUT if log_dir else subprocess.DEVNULL,
        )
        self.kc = None

    def ready(self) -> "KernelHandle":
        if self.kc is None:
            kc = self.km.client()
            kc.start_channels()
            kc.wait_for_ready(timeout=EXEC_TIMEOUT)
            self.kc = kc
        return self

    def shutdown(self) -> None:
        try:
            if self.kc is not None:
                self.kc.stop_channels()
        finally:
            try:
                self.km.shutdown_kernel(now=True)
            except Exception:
                pass
            import shutil

            shutil.rmtree(self.workdir, ignore_errors=True)


class KernelPool:
    """Keeps a few kernels booting in the background.

    Booting a flowbook_kernel (IPython + pandas + patches) takes ~2-3 s; each
    stress test needs a pristine one. Starting the next kernels while the
    current test runs hides most of that latency.
    """

    def __init__(self, size: int):
        self.size = max(1, size)
        self._spares: deque = deque()
        self._lock = threading.Lock()
        for _ in range(self.size):
            self._spawn()

    def _spawn(self) -> None:
        q: "queue.Queue" = queue.Queue(maxsize=1)

        def boot():
            # Retry: importing flowbook reinstalls the kernelspec in every
            # process (make_kernels on import), so a concurrent boot can
            # transiently see NoSuchKernel or a slow start.
            err: Optional[BaseException] = None
            for _ in range(3):
                handle = None
                try:
                    handle = KernelHandle()
                    q.put(handle.ready())
                    return
                except BaseException as e:
                    err = e
                    if handle is not None:
                        try:
                            handle.shutdown()
                        except Exception:
                            pass
                    time.sleep(1)
            q.put(err)  # surface persistent boot failures to the test

        threading.Thread(target=boot, daemon=True).start()
        with self._lock:
            self._spares.append(q)

    def acquire(self) -> KernelHandle:
        with self._lock:
            q = self._spares.popleft()
        self._spawn()
        got = q.get(timeout=EXEC_TIMEOUT * 4)  # covers boot retries
        if isinstance(got, BaseException):
            raise got
        return got

    def close(self) -> None:
        with self._lock:
            spares = list(self._spares)
            self._spares.clear()
        for q in spares:
            try:
                got = q.get(timeout=EXEC_TIMEOUT)
            except queue.Empty:
                continue
            if isinstance(got, KernelHandle):
                got.shutdown()


# =============================================================================
# Notebook driver
# =============================================================================


def _same_ast(a: str, b: str) -> bool:
    """True if two sources differ only cosmetically (comments/whitespace)."""
    import ast

    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return a == b


# Source run (untracked, in a private dict) to fingerprint the user namespace.
# Values are rendered losslessly enough to catch dtype, index and value
# differences; memory addresses and temp paths are normalized away, and
# objects that carry process identity (open files, locks) are skipped.
_SNAPSHOT_SRC = r"""
import io, re, types
def _render(v):
    try:
        if hasattr(v, 'to_json') and (hasattr(v, 'dtypes') or hasattr(v, 'dtype')):
            dt = str(getattr(v, 'dtypes', getattr(v, 'dtype', '')))
            try:
                body = v.to_json(orient='split', date_format='iso', double_precision=15)
            except Exception:
                body = repr(v)
            return (type(v).__name__, body, dt)
        if hasattr(v, 'tolist') and hasattr(v, 'dtype'):
            return (type(v).__name__, repr(v.tolist()), str(v.dtype))
        return re.sub(r' at 0x[0-9a-fA-F]+', ' at 0x?', repr(v))
    except Exception as e:
        return '<unrenderable %s: %s>' % (type(v).__name__, type(e).__name__)
SKIP = (io.IOBase, types.ModuleType)
result = {}
for k, v in list(g.items()):
    if k.startswith('_') or k in ('In', 'Out', 'exit', 'quit', 'get_ipython', 'open'):
        continue
    if callable(v) or isinstance(v, SKIP) or type(v).__name__ in ('lock', 'RLock'):
        continue
    result[k] = _render(v)
"""
_SNAPSHOT_EXPR = (
    "(lambda __d: (exec(" + repr(_SNAPSHOT_SRC) + ", __d), __d['result'])[1])"
    "({'g': globals()})"
)


class Notebook:
    """A notebook (ordered cells with sources) bound to one kernel."""

    def __init__(self, handle: KernelHandle, spawn=None):
        self.handle = handle
        self.kc = handle.kc
        self.order: List[str] = []
        self.sources: Dict[str, str] = {}
        self.history: List[CellResult] = []
        # Output of the last *accepted* execution of each cell, and the source
        # it ran with: what a clean cell claims a fresh rerun reproduces.
        self.accepted: Dict[str, CellResult] = {}
        # Callable returning a fresh KernelHandle (for the rerun oracle).
        self._spawn = spawn
        # Seconds to wait for a reply; tests that may hit a kernel hang lower it.
        self.timeout = EXEC_TIMEOUT

    # -- structure -----------------------------------------------------------

    def cells(self, **sources: str) -> "Notebook":
        """Define (or redefine) cells. New ids are appended in kwarg order."""
        for cid, src in sources.items():
            if cid not in self.order:
                self.order.append(cid)
            self.sources[cid] = src
        return self

    def set_order(self, order: Sequence[str]) -> Dict[str, Any]:
        """Reorder/insert/delete cells; returns the post-update sync state."""
        self.order = list(order)
        for cid in list(self.sources):
            if cid not in self.order:
                del self.sources[cid]
        self._command({"type": "notebook_structure", "cell_order": self.order})
        return self.sync()

    # -- execution -----------------------------------------------------------

    def run(self, cell_id: str, code: Optional[str] = None) -> CellResult:
        """Execute a cell (optionally with new source, which is recorded)."""
        if code is not None:
            if cell_id not in self.order:
                self.order.append(cell_id)
            self.sources[cell_id] = code
        code = self.sources[cell_id]
        self.kc.set_cell_order(self.order)
        res = self._execute(code, cell_id=cell_id)
        self.history.append(res)
        if res.status == "ok":
            self.accepted[cell_id] = res
        return res

    def run_stale(self, max_steps: int = 50) -> None:
        """Repair: repeatedly run the first stale cell (document order),
        asserting each is accepted, until nothing is stale."""
        for _ in range(max_steps):
            stale = self.stale()
            if not stale:
                return
            first = next(c for c in self.order if c in stale)
            self.run(first).ok()
        raise AssertionError(f"still stale after {max_steps} reruns: {self.stale()}")

    def run_all(self) -> List[CellResult]:
        """Run every cell top-to-bottom, asserting each is accepted."""
        return [self.run(cid).ok() for cid in self.order]

    def edit(self, cell_id: str, new_source: str) -> List[str]:
        """Edit a cell's source ([Inst-Edit]); returns stale cells afterward."""
        self.sources[cell_id] = new_source
        self._command({"type": "cell_edited", "cell_id": cell_id, "source": new_source})
        return self.stale()

    def set_continue_after_violation(self, enabled: bool) -> None:
        self._command({"type": "continue_after_violation", "enabled": enabled})

    # -- the rerun-consistency oracle ----------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """Fingerprint of every plain user variable (untracked)."""
        import ast

        return ast.literal_eval(self.eval(_SNAPSHOT_EXPR))

    def assert_rerun_consistent(self, compare_namespace: bool = True) -> None:
        """The guarantee FlowBook exists to provide (REPRODUCIBILITY_PRIMER.md):

            if every cell is CLEAN, running the notebook top-to-bottom in a
            fresh kernel reproduces every cell's recorded output.

        Precondition: the notebook reports no stale cells. The oracle replays
        the current sources in a brand-new kernel and compares, cell by cell,
        stdout and the displayed result against the last accepted run, then
        compares the final namespaces.
        """
        stale = self.stale()
        assert stale == [], f"oracle precondition: notebook has stale cells {stale}"
        never_run = [c for c in self.order if c not in self.accepted]
        assert not never_run, f"oracle precondition: cells never accepted {never_run}"
        for cid in self.order:
            assert _same_ast(self.accepted[cid].code, self.sources[cid]), (
                f"cell {cid!r} is clean but its source differs from its last "
                f"accepted run (an edit was not marked stale)"
            )
        assert self._spawn is not None, "notebook was built without a spawner"

        fresh_handle = self._spawn()
        try:
            fresh = Notebook(fresh_handle)
            fresh.cells(**{cid: self.sources[cid] for cid in self.order})
            problems = []
            for cid in self.order:
                r = fresh.run(cid)
                if r.status != "ok":
                    problems.append(f"cell {cid!r} fails on fresh rerun:\n{r.describe()}")
                    break
                rec = self.accepted[cid]
                if (r.stdout, r.result) != (rec.stdout, rec.result):
                    problems.append(
                        f"cell {cid!r} output differs on fresh rerun:\n"
                        f"  recorded stdout={rec.stdout!r} result={rec.result!r}\n"
                        f"  rerun    stdout={r.stdout!r} result={r.result!r}"
                    )
            if not problems and compare_namespace:
                mine, theirs = self.snapshot(), fresh.snapshot()
                for k in sorted(set(mine) | set(theirs)):
                    if mine.get(k, "<unbound>") != theirs.get(k, "<unbound>"):
                        problems.append(
                            f"variable {k!r} differs after fresh rerun:\n"
                            f"  session={str(mine.get(k, '<unbound>'))[:300]}\n"
                            f"  rerun  ={str(theirs.get(k, '<unbound>'))[:300]}"
                        )
            assert not problems, (
                "notebook is all-clean but NOT rerun consistent:\n" + "\n".join(problems)
            )
        finally:
            fresh_handle.shutdown()

    # -- inspection (never tracked) ------------------------------------------

    def sync(self) -> Dict[str, Any]:
        res = self._command({"type": "sync"})
        return res.metadata or {}

    def stale(self) -> List[str]:
        return list(self.sync().get("stale_cells", []))

    def reasons(self, cell_id: str) -> Set[str]:
        rs = self.sync().get("staleness_reasons", {}).get(cell_id, [])
        return {r["type"] for r in rs}

    def eval(self, expr: str) -> str:
        """repr() of an expression evaluated in the user namespace, untracked.

        Uses user_expressions on an empty execute: empty code bypasses the
        enforcer and is not run under track_execution.
        """
        self.kc.set_cell_order(self.order)
        msg_id = self.kc.execute("", silent=True, store_history=False,
                                 user_expressions={"v": expr})
        reply = self._shell_reply(msg_id)
        self._drain_iopub(msg_id)
        ue = reply["content"]["user_expressions"]["v"]
        if ue["status"] != "ok":
            raise AssertionError(f"eval({expr!r}) failed: {ue.get('ename')}: {ue.get('evalue')}")
        return ue["data"]["text/plain"]

    def value(self, expr: str) -> Any:
        """Evaluate expr and literal_eval its repr (for simple values)."""
        import ast

        return ast.literal_eval(self.eval(expr))

    def defined(self, name: str) -> bool:
        return self.value(f"{name!r} in globals()")

    # -- wire protocol -------------------------------------------------------

    def _command(self, msg: Dict[str, Any]) -> CellResult:
        self.kc.set_cell_order(self.order)
        msg_id = self.kc.send_flowbook_command(msg)
        return self._collect(msg_id, cell_id="", code="")

    def _execute(self, code: str, cell_id: str) -> CellResult:
        msg_id = self.kc.execute(code, cell_id=cell_id)
        return self._collect(msg_id, cell_id=cell_id, code=code)

    def _shell_reply(self, msg_id: str) -> Dict[str, Any]:
        while True:
            reply = self.kc.get_shell_msg(timeout=self.timeout)
            if reply["parent_header"].get("msg_id") == msg_id:
                return reply

    def _drain_iopub(self, msg_id: str) -> List[Dict[str, Any]]:
        msgs = []
        while True:
            m = self.kc.get_iopub_msg(timeout=self.timeout)
            if m["parent_header"].get("msg_id") != msg_id:
                continue
            msgs.append(m)
            if m["msg_type"] == "status" and m["content"]["execution_state"] == "idle":
                return msgs

    def _collect(self, msg_id: str, cell_id: str, code: str) -> CellResult:
        iopub = self._drain_iopub(msg_id)
        reply = self._shell_reply(msg_id)["content"]
        res = CellResult(cell_id=cell_id, code=code, status=reply["status"],
                         ename=reply.get("ename"), evalue=reply.get("evalue"))
        for m in iopub:
            mt, c = m["msg_type"], m["content"]
            if mt == "flowbook_update":
                fb = c.get("flowbook", {})
                if fb.get("type") == "violation":
                    res.violations.append(fb)
                elif fb.get("type") == "metadata":
                    res.metadata = fb
            elif mt == "stream":
                if c.get("name") == "stdout":
                    res.stdout += c.get("text", "")
                else:
                    res.stderr += c.get("text", "")
            elif mt == "execute_result":
                res.result = c.get("data", {}).get("text/plain")
            elif mt == "error" and res.ename is None:
                res.ename, res.evalue = c.get("ename"), c.get("evalue")
        return res
