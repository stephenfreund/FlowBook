"""
Which magic-only cells may skip reproducibility tracking.

Only comment lines, shell (!) lines and allow-listed state-free line magics
(plus FlowBook's own control magics) are untracked. Any other magic can run
code in the user namespace (e.g. `%time x.append(1)`, `%run -i script.py`)
and must go through the checkpoint/diff path. The end-to-end behavior on a
real kernel is covered in test_conformance_realkernel.py.
"""

import pytest

from flowbook.kernel.flowbook_kernel import FlowbookKernel


class _Stub:
    """Just enough of FlowbookKernel for the classifier."""

    _STATE_FREE_MAGICS = FlowbookKernel._STATE_FREE_MAGICS
    _CONFIG_MAGICS = FlowbookKernel._CONFIG_MAGICS

    def _own_magic_names(self):
        return frozenset({"flowbook_status", "flowbook_stale", "continue_after_violation",
                          "virtual_fs", "measure_rerun_overhead"})

    _is_untracked_magic_cell = FlowbookKernel._is_untracked_magic_cell


@pytest.mark.parametrize("code", [
    "%matplotlib inline",
    "# just a comment",
    "!pip install foo",
    "%pip install foo\n%load_ext autoreload\n%autoreload 2",
    "%config InlineBackend.figure_format = 'retina'  # crisp",
    "%flowbook_status",
    "%continue_after_violation on\n%virtual_fs off",
])
def test_untracked(code):
    assert _Stub()._is_untracked_magic_cell(code)


@pytest.mark.parametrize("code", [
    "%time x.append(99)",
    "%timeit -n1 y = f(x)",
    "%run -i script.py",
    "%store -r df",
    "%reset -f",
    "%xdel x",
    "%env SEED=1",
    "%cd data",
    "%%time\n# only a comment",
    "%matplotlib inline\n%time x = 1",       # one tracked magic makes the cell tracked
    "x = 1",
    "%matplotlib inline\nx = 1",
    "%",                                      # degenerate
    "%who\n\n# done",                          # inspectors read user variables (T8)
    "%matplotlib inline  # __flowbook_force_checkpoint__",
])
def test_tracked(code):
    assert not _Stub()._is_untracked_magic_cell(code)


def test_code_executing_magics_not_allow_listed():
    for name in ("time", "timeit", "prun", "run", "store", "reset", "xdel",
                 "aimport", "env", "cd", "capture", "debug"):
        assert name not in FlowbookKernel._STATE_FREE_MAGICS
