"""
Stress: special-purpose paths in checkpointing and diffing.

Targets the optimizations and special cases that only matter across several
cells: incremental checkpoint reuse, the deep-copy container caches, the
DataFrame-subset optimization, OPT_ACCESSED_VARS_ONLY, ML/scientific objects,
magics and %diagnostic cells, the uncopyable-as-write mode, and state that
lives outside the user namespace.
"""

import pytest

NRW = "no_read_and_write"
NWAR = "no_write_after_read"
UM = "unrecoverable_mutation"
MUTATION = (NRW, UM, NWAR)


# =============================================================================
# Caches and checkpoint reuse across cells
# =============================================================================


LARGE_LIST_BUG = (
    "BUG: after a rejected mutation of a large (>= _LARGE_LIST_THRESHOLD) "
    "primitive list is rolled back, a later in-place mutation of the same "
    "list is accepted undetected. Likely cause: are_primitive_containers_equal "
    "short-circuits the diff on the content hash cached when the live list "
    "was copied, without re-hashing the (now mutated) live list.")


class TestCheckpointReuse:

    @pytest.mark.parametrize("n", [
        10,
        pytest.param(1000, marks=pytest.mark.xfail(strict=True, reason=LARGE_LIST_BUG)),
    ])
    def test_mutation_after_rolled_back_mutation(self, nb, n):
        nb.cells(a=f"big = list(range({n}))", b="s = sum(big)", c="big.append(1)", d="big[1] = 7")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        nb.run("d").rejected_any(*MUTATION)
        assert nb.value("big[1]") == 1

    def test_mutation_after_unrelated_cells_detected_and_restored(self, nb):
        """Cells that do not touch `big` let the checkpoint reuse its earlier
        copy; a later mutation must still be detected and fully undone."""
        nb.cells(
            a="big = list(range(100000))",
            b="s = sum(big)",
            c="t = 1",
            d="u = t + 1",
            e="big[0] = -1",
        )
        for cid in "abcd":
            nb.run(cid).ok()
        nb.run("e").rejected_any(*MUTATION)
        assert nb.value("big[0]") == 0
        assert nb.value("len(big)") == 100000

    @pytest.mark.xfail(strict=True, reason=LARGE_LIST_BUG)
    def test_repeated_rejections_do_not_corrupt_reused_copy(self, nb):
        nb.cells(a="big = list(range(50000))", b="s = sum(big)", c="big.append(1)", d="big[1] = 7", e="big.clear()")
        nb.run("a").ok()
        nb.run("b").ok()
        for cid in "cde":
            nb.run(cid).rejected_any(*MUTATION)
            assert nb.value("(len(big), big[0], big[1], big[-1])") == (50000, 0, 1, 49999)

    def test_primitive_list_cache_does_not_mask_mutation(self, nb):
        """Lists of immutables are cached as 'known immutable content'; a
        mutation in a later cell must invalidate that knowledge."""
        nb.cells(a="v = [1, 2, 3]", b="n = sum(v)", c="w = len(v)", d="v[0] = 100")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").ok()
        nb.run("d").rejected_any(*MUTATION)
        assert nb.value("v") == [1, 2, 3]

    def test_cached_container_rebound_then_mutated(self, nb):
        nb.cells(a="v = [1, 2, 3]", b="n = sum(v)", c="v = [9, 9]", d="m = sum(v)", e="v.append(0)")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c")  # may be rejected (NWAR on v read by b) — either way continue
        nb.run("d")
        r = nb.run("e")
        assert r.status == "error", r.describe()

    def test_value_restored_after_rollback_is_independent_copy(self, nb):
        """After rollback, the restored value must not share structure with the
        checkpoint (a second mutation attempt must again be detected)."""
        nb.cells(a="v = {'k': [1]}", b="seen = list(v['k'])", c="v['k'].append(2)")
        nb.run("a").ok()
        nb.run("b").ok()
        for _ in range(3):
            nb.run("c").rejected_any(*MUTATION)
            assert nb.value("v") == {"k": [1]}

    @pytest.mark.parametrize("flag", ["0", "1"])
    def test_accessed_vars_only_flag_agrees(self, nb_factory, flag):
        nb = nb_factory(FLOWBOOK_OPT_ACCESSED_VARS_ONLY=flag)
        nb.cells(a="p = [1]\nq = {'p': p}", b="n = len(q['p'])", c="p.append(2)")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        assert nb.value("q") == {"p": [1]}


class TestDataFrameSubsets:

    SETUP = "import pandas as pd\ndf = pd.DataFrame({'a': list(range(20)), 'b': [float(i) for i in range(20)]})"

    def test_subset_mutation_rejected_and_df_untouched(self, nb):
        nb.cells(a=self.SETUP, b="sub = df[df['a'] > 10]", c="seen = sub['b'].tolist()", d="sub.loc[sub.index[0], 'b'] = -1.0")
        for cid in "abc":
            nb.run(cid).ok()
        df_before = nb.eval("df.to_dict('list').__repr__()")
        nb.run("d").rejected_any(*MUTATION)
        assert nb.value("float(sub['b'].iloc[0])") == 11.0
        assert nb.eval("df.to_dict('list').__repr__()") == df_before

    def test_iloc_slice_subset(self, nb):
        nb.cells(a=self.SETUP, b="head = df.iloc[:5]", c="seen = head['a'].tolist()", d="head.iloc[0, 0] = 99")
        for cid in "abc":
            nb.run(cid).ok()
        nb.run("d").rejected_any(*MUTATION)
        assert nb.value("head['a'].tolist()") == [0, 1, 2, 3, 4]
        assert nb.value("int(df.loc[0, 'a'])") == 0

    def test_parent_mutation_does_not_corrupt_subset(self, nb):
        nb.cells(a=self.SETUP, b="sub = df[['a']].copy()", c="seen = sub['a'].sum()", d="df.loc[0, 'a'] = 1000")
        for cid in "abc":
            nb.run(cid).ok()
        r = nb.run("d")
        assert nb.value("int(sub['a'].sum())") == 190
        if r.status == "ok":
            nb.assert_rerun_consistent()

    def test_many_subsets_of_same_parent(self, nb):
        nb.cells(a=self.SETUP, b="parts = [df.iloc[i:i + 5] for i in range(0, 20, 5)]",
                 c="tot = sum(int(p['a'].sum()) for p in parts)", d="parts[2].iloc[0, 0] = -5")
        for cid in "abc":
            nb.run(cid).ok()
        nb.run("d").rejected_any(*MUTATION)
        assert nb.value("int(parts[2]['a'].iloc[0])") == 10


# =============================================================================
# Machine-learning / scientific objects
# =============================================================================


class TestMLObjects:

    SETUP = (
        "import numpy as np\n"
        "from sklearn.linear_model import LinearRegression\n"
        "X = np.arange(10, dtype=float).reshape(-1, 1)\n"
        "y = 2 * X.ravel() + 1"
    )

    def test_fit_on_model_from_earlier_cell_is_unrecoverable(self, nb):
        nb.cells(a=self.SETUP + "\nmodel = LinearRegression()", b="model.fit(X, y)")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)
        assert nb.value("hasattr(model, 'coef_')") is False

    def test_fit_fresh_model_in_same_cell_is_fine(self, nb):
        nb.cells(a=self.SETUP, b="model = LinearRegression().fit(X, y)", c="pred = float(model.predict([[20.0]])[0])")
        nb.run_all()
        assert round(nb.value("pred"), 6) == 41.0
        nb.assert_rerun_consistent()

    def test_refit_after_prediction_cell(self, nb):
        nb.cells(a=self.SETUP, b="model = LinearRegression().fit(X, y)", c="coef = float(model.coef_[0])",
                 d="model.fit(X, 3 * X.ravel())")
        for cid in "abc":
            nb.run(cid).ok()
        nb.run("d").rejected_any(*MUTATION)
        assert round(nb.value("float(model.coef_[0])"), 6) == 2.0

    def test_set_params_is_mutation(self, nb):
        nb.cells(a="from sklearn.linear_model import Ridge\nm = Ridge(alpha=1.0)", b="a1 = m.alpha", c="m.set_params(alpha=5.0)")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        assert nb.value("m.alpha") == 1.0

    def test_pipeline_fit(self, nb):
        nb.cells(
            a=self.SETUP + "\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\n"
                           "pipe = make_pipeline(StandardScaler(), LinearRegression())",
            b="pipe.fit(X, y)",
        )
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)

    def test_scipy_sparse_mutation(self, nb):
        nb.cells(a="import scipy.sparse as sp\nm = sp.lil_matrix((3, 3))", b="nnz = m.nnz", c="m[0, 0] = 1.0")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        assert nb.value("m.nnz") == 0

    def test_numpy_generator_state_detected(self, nb):
        nb.cells(a="import numpy as np\nrng = np.random.default_rng(42)", b="sample = rng.integers(0, 100, 3).tolist()")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)

    def test_numpy_generator_created_and_used_in_one_cell(self, nb):
        nb.cells(a="import numpy as np\nrng = np.random.default_rng(42)\nsample = rng.integers(0, 100, 3).tolist()",
                 b="print(sample)")
        nb.run_all()
        nb.assert_rerun_consistent()


# =============================================================================
# Magics, shell lines and %diagnostic
# =============================================================================


class TestMagics:

    @pytest.mark.parametrize("src", [
        pytest.param("%time x = x + 1", id="line_time", marks=pytest.mark.xfail(strict=True, reason=(
            "BUG: a cell consisting of a single line magic is classified as "
            "'pure magic' by _is_pure_magic and executed without the enforcer, "
            "but %time/%prun/%%capture-style magics run arbitrary user code: "
            "`%time x = x + 1` is accepted and accumulates on every rerun."))),
        pytest.param("%%time\nx = x + 1", id="cell_time"),
    ])
    def test_timing_magic_still_enforced(self, nb, src):
        """Code wrapped in a timing magic still runs user code: it must be
        tracked like any other cell (here: read+write of x)."""
        nb.cells(a="x = 1", b=src)
        nb.run("a").ok()
        r = nb.run("b")
        if r.status == "ok":
            nb.run("b")
            assert nb.value("x") == 1, "magic-wrapped read-modify-write accumulated across reruns"
        else:
            r.rejected(NRW)
            assert nb.value("x") == 1

    def test_shell_line_runs_untracked_without_reading_everything(self, nb):
        nb.cells(a="prefix = 'abc'", b="!echo {prefix}\ny = 1")
        nb.run("a").ok()
        r = nb.run("b")
        assert r.status == "ok", r.describe()
        assert "abc" in r.stdout

    def test_diagnostic_cell_does_not_participate(self, nb):
        nb.cells(a="x = 1", b="%diagnostic\nprint(x)", c="x2 = x + 1")
        nb.run_all()
        nb.edit("a", "x = 5")
        nb.run("a").ok()
        assert "b" not in nb.stale()
        assert "c" in nb.stale()

    def test_diagnostic_cell_reading_does_not_block_later_write(self, nb):
        nb.cells(a="x = 1", b="%diagnostic\nprint(x)", c="x = 2")
        nb.run_all()
        assert nb.value("x") == 2

    def test_pure_magic_cell_skips_enforcement(self, nb):
        nb.cells(a="x = 1", b="%who")
        nb.run_all()
        assert nb.stale() == []


# =============================================================================
# Uncopyable-as-write mode
# =============================================================================


class TestUncopyableAsWrite:

    def test_generator_reads_allowed_and_treated_as_written(self, nb_factory):
        nb = nb_factory(FLOWBOOK_UNCOPYABLE_AS_WRITE="1")
        nb.cells(a="g = (i for i in range(5))", b="first = next(g)")
        nb.run("a").ok()
        r = nb.run("b")
        # The generator is advanced by b; in this conservative mode it is in W,
        # so b reads and writes g.
        assert r.status == "ok" or r.rejected_flag, r.describe()
        if r.status == "ok":
            nb.run("b")
            assert nb.value("first") == 0 or nb.stale(), "consumed generator state leaked"


# =============================================================================
# State outside the user namespace
# =============================================================================


@pytest.mark.xfail(strict=True, reason=(
    "LIMITATION: modules are never checkpointed or diffed, so mutating module "
    "attributes (here a counter on `math`) is invisible: the incrementing cell "
    "is accepted on every rerun and the notebook diverges from a fresh run."))
def test_module_attribute_mutation(nb):
    nb.cells(a="import math\nmath.counter = 0", b="math.counter += 1", c="print(math.counter)")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.run("b")
    nb.run("c").ok()
    nb.assert_rerun_consistent()


@pytest.mark.xfail(strict=True, reason=(
    "LIMITATION: pandas global options live in the pandas module; an option "
    "change in a later cell alters earlier cells' recorded output without "
    "staling them."))
def test_pandas_global_option_affects_earlier_output(nb):
    nb.cells(
        a="import pandas as pd\ns = pd.Series([1.23456789])",
        b="print(s.to_string())",
        c="pd.set_option('display.precision', 2)",
    )
    nb.run_all()
    nb.edit("b", "print(s.to_string())  # rerun")
    nb.run("b").ok()
    nb.assert_rerun_consistent()


def test_environment_variable_side_effect_is_not_namespace_state(nb):
    """os.environ is process state; documenting that FlowBook accepts it."""
    nb.cells(a="import os\nos.environ['FB_STRESS'] = '1'", b="flag = os.environ.get('FB_STRESS')")
    nb.run_all()
    nb.assert_rerun_consistent()
