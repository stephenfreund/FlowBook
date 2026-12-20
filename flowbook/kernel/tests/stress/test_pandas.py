"""
Stress: pandas entry points through the real column / structural trackers.

FlowBook tracks DataFrames at column granularity (Col / Cols / Rows
locations). For every read form and every mutation API we check:

* conflict  — a mutation of a column some earlier cell read is rejected and
  rolled back (the DataFrame is restored exactly: values, dtypes, index);
* precision — a mutation of a column nobody read is accepted, and the
  notebook stays rerun consistent (fresh-kernel oracle);
* non-mutating operations never count as writes of their input.
"""

import pytest

NRW = "no_read_and_write"
NRBW = "no_read_before_write"
NWAR = "no_write_after_read"
UM = "unrecoverable_mutation"
CONFLICT = (NWAR, UM, NRW)

SETUP = (
    "import pandas as pd\n"
    "import numpy as np\n"
    "df = pd.DataFrame({'a': [1, 2, 3], 'b': [4.0, np.nan, 6.0], 'c': ['x', 'y', 'x']})"
)

# Exact fingerprint of df for rollback checks.
FP = "(df.to_dict('list').__repr__(), str(df.dtypes.to_dict()), df.index.tolist(), df.columns.tolist())"


def _fingerprint(nb):
    return nb.eval(FP)


AT_IAT_BUG = (
    "BUG: scalar access through .at/.iat is not recorded as a column read "
    "(only Var(df)), so column-level conflicts and forward staleness miss it.")

NON_STR_LABEL_BUG = (
    "BUG (severe): TrackingData declares column names as str; a frame with "
    "non-string column labels (ints, MultiIndex tuples, the result of df.T) "
    "makes get_tracking_data() raise pydantic ValidationError inside "
    "_do_execute_impl, the exception escapes and no execute_reply is ever "
    "sent, so the cell hangs forever.")


MERGE_BUG = (
    "BUG: DataFrame.merge is tracked as reading only its `on` key columns, "
    "but the result carries every column of both frames, so writing (or "
    "adding) any other column above the merge does not stale it.")

ADDED_COLUMN_BUG = (
    "BUG: whole-frame operations implemented via ALL_COL_READ_METHODS (sum, "
    "mean, isna...), repr() and pd.concat record per-column reads of the "
    "columns that exist, but no read of the column *set*; adding a column "
    "above the reader is a Cols write that conflicts with nothing, so the "
    "reader stays clean while a fresh rerun includes the new column.")


def _p(rows, xfails=None):
    """Build pytest params from (id, value...) rows; xfails maps id -> reason."""
    xfails = xfails or {}
    out = []
    for row in rows:
        rid, vals = row[0], row[1:]
        marks = []
        if rid in xfails:
            reason, hangs = xfails[rid] if isinstance(xfails[rid], tuple) else (xfails[rid], False)
            marks.append(pytest.mark.xfail(strict=True, reason=reason))
            if hangs:
                marks.append(pytest.mark.hangs_kernel)
        out.append(pytest.param(*vals, id=rid, marks=marks))
    return out


# =============================================================================
# Read forms
# =============================================================================


# Read forms that observe column `a` (and possibly row structure) but not b.
READS_A = [
    ("getitem", "r = df['a'].sum()"),
    ("attribute", "r = df.a.max()"),
    ("list_getitem", "r = df[['a']].sum().sum()"),
    ("loc_col", "r = df.loc[:, 'a'].tolist()"),
    ("loc_cell", "r = df.loc[0, 'a']"),
    ("loc_list", "r = df.loc[:, ['a']].values.tolist()"),
    ("iloc_col", "r = df.iloc[:, 0].tolist()"),
    ("iloc_cell", "r = df.iloc[1, 0]"),
    ("at", "r = df.at[0, 'a']"),
    ("iat", "r = df.iat[0, 0]"),
    ("bool_mask", "r = df.loc[df['a'] > 1, 'a'].tolist()"),
    ("series_apply", "r = df['a'].apply(lambda v: v + 1).tolist()"),
    ("groupby_col", "r = df.groupby('c')['a'].sum().to_dict()"),
    ("sort_values_by", "r = df.sort_values('a')['c'].tolist()"),
    ("drop_duplicates_subset", "r = len(df.drop_duplicates(subset=['a']))"),
    ("query", "r = len(df.query('a > 1'))"),
    ("eval", "r = df.eval('a * 2').tolist()"),
    ("series_values", "r = df['a'].values.tolist()"),
    ("series_to_numpy", "r = df['a'].to_numpy().tolist()"),
    ("iterate_series", "r = [v for v in df['a']]"),
    ("describe_series", "r = df['a'].describe().to_dict()"),
]

# Read forms that observe the whole frame (every column).
READS_ALL = [
    ("sum", "r = df.sum(numeric_only=True).to_dict()"),
    ("mean", "r = df.mean(numeric_only=True).to_dict()"),
    ("describe", "r = df.describe().to_dict()"),
    ("to_dict", "r = df.to_dict()"),
    ("values", "r = df.values.tolist()"),
    ("to_numpy", "r = df.to_numpy().tolist()"),
    ("iterrows", "r = [row.tolist() for _, row in df.iterrows()]"),
    ("itertuples", "r = list(df.itertuples(index=False))"),
    ("apply_rows", "r = df.apply(lambda row: str(row['a']) + str(row['b']), axis=1).tolist()"),
    ("copy", "snap = df.copy()"),
    ("repr", "r = repr(df)"),
    ("head", "r = df.head(2).to_dict()"),
    ("equals", "r = df.equals(df.copy())"),
    ("concat", "r = pd.concat([df, df]).to_dict()"),
    ("merge", "r = df.merge(df, on='c').to_dict()"),
    ("isna", "r = df.isna().to_dict()"),
]

# Read forms that observe only structure (row count / column names).
READS_STRUCTURE = [
    ("len", "r = len(df)"),
    ("shape", "r = df.shape"),
    ("columns", "r = list(df.columns)"),
    ("index", "r = df.index.tolist()"),
    ("empty", "r = df.empty"),
    ("dtypes", "r = df.dtypes.astype(str).to_dict()"),
]


@pytest.mark.parametrize("read", _p(READS_A, {"at": AT_IAT_BUG, "iat": AT_IAT_BUG}))
def test_column_read_conflicts_with_later_column_write(nb, read):
    nb.cells(a=SETUP, b=read, c="df['a'] = 0")
    nb.run("a").ok()
    rb = nb.run("b").ok()
    assert any(x.startswith("df") for x in rb.reads), rb.describe()
    before = _fingerprint(nb)
    nb.run("c").rejected_any(*CONFLICT)
    assert _fingerprint(nb) == before, "column write survived rollback"


# query/eval parse an expression string and conservatively read every column.
READS_A_PRECISE = [r for r in READS_A if r[0] not in ("query", "eval")]


@pytest.mark.parametrize("read", _p(READS_A_PRECISE))
def test_column_read_is_precise_wrt_other_column_write(nb, read):
    """Writing column b must not invalidate a cell that read only a."""
    nb.cells(a=SETUP, b=read, c="df['b'] = 0.0")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.run("c").ok()
    assert "b" not in nb.stale()
    nb.assert_rerun_consistent()


@pytest.mark.parametrize("read", _p(READS_A))
def test_column_read_conflicts_with_row_drop(nb, read):
    nb.cells(a=SETUP, b=read, c="df.drop(index=[0], inplace=True)")
    nb.run("a").ok()
    nb.run("b").ok()
    before = _fingerprint(nb)
    nb.run("c").rejected_any(*CONFLICT)
    assert _fingerprint(nb) == before


@pytest.mark.parametrize("read", _p(READS_ALL, {"merge": MERGE_BUG}))
def test_whole_frame_read_conflicts_with_any_column_write(nb, read):
    nb.cells(a=SETUP, b=read, c="df['b'] = 0.0")
    nb.run("a").ok()
    nb.run("b").ok()
    before = _fingerprint(nb)
    nb.run("c").rejected_any(*CONFLICT)
    assert _fingerprint(nb) == before


def _insert_writer_above_reader(nb, read, write):
    """Run setup + reader, then insert `write` between them and run it. The
    reader observed df before the write; in document order it now comes
    after, so it must be stale (or the write rejected). Repair and check the
    notebook against a fresh rerun."""
    nb.cells(a=SETUP, b=read)
    nb.run_all()
    nb.sources["w"] = write
    nb.set_order(["a", "w", "b"])
    r = nb.run("w")
    if r.status != "ok":
        r.rejected()
        return
    nb.run_stale()
    nb.assert_rerun_consistent()


@pytest.mark.parametrize("read", _p(READS_A, {"at": AT_IAT_BUG, "iat": AT_IAT_BUG}))
def test_column_write_inserted_above_column_reader(nb, read):
    _insert_writer_above_reader(nb, read, "df['a'] = 7")


@pytest.mark.parametrize("read", _p(READS_ALL, {"merge": MERGE_BUG}))
def test_column_write_inserted_above_whole_frame_reader(nb, read):
    _insert_writer_above_reader(nb, read, "df['b'] = 0.5")


@pytest.mark.parametrize("read", _p(READS_ALL, {k: ADDED_COLUMN_BUG for k in
                                                ("sum", "mean", "isna", "repr", "concat", "merge")}))
def test_added_column_inserted_above_whole_frame_reader(nb, read):
    """A new column changes what every whole-frame read sees."""
    _insert_writer_above_reader(nb, read, "df['z'] = 1")


@pytest.mark.parametrize("read", _p(READS_A + READS_STRUCTURE))
def test_row_drop_inserted_above_reader(nb, read):
    _insert_writer_above_reader(nb, read, "df.drop(index=[1], inplace=True)")


@pytest.mark.parametrize("read", [r[1] for r in READS_STRUCTURE], ids=[r[0] for r in READS_STRUCTURE])
def test_structure_read_conflicts_with_structural_change(nb, read):
    """Each structural read must be invalidated by a change to what it saw."""
    change = {
        "r = len(df)": "df.drop(index=[0], inplace=True)",
        "r = df.shape": "df['z'] = 1",
        "r = list(df.columns)": "df['z'] = 1",
        "r = df.index.tolist()": "df.index = [10, 11, 12]",
        "r = df.empty": "df.drop(index=[0, 1, 2], inplace=True)",
        "r = df.dtypes.astype(str).to_dict()": "df['a'] = df['b'].astype(str)",
    }[read]
    nb.cells(a=SETUP, b=read, c=change)
    nb.run("a").ok()
    nb.run("b").ok()
    before = _fingerprint(nb)
    nb.run("c").rejected_any(*CONFLICT)
    assert _fingerprint(nb) == before


@pytest.mark.parametrize("read", [
    pytest.param("r = len(df)", id="len"),
    pytest.param("r = df.shape[0]", id="nrows", marks=pytest.mark.xfail(strict=True, reason=(
        "PRECISION: df.shape is recorded as a structural read of columns, index "
        "and shape together, and an in-place value write to an existing column "
        "is treated as conflicting with it (NoWriteAfterRead) although neither "
        "the row count nor the column set changed."))),
    pytest.param("r = df.index.tolist()", id="index"),
])
def test_row_structure_read_unaffected_by_value_write(nb, read):
    """Overwriting the values of an existing column leaves row structure intact."""
    nb.cells(a=SETUP, b=read, c="df['b'] = 0.0")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.run("c").ok()
    nb.assert_rerun_consistent()


# =============================================================================
# Mutation APIs
# =============================================================================


# (id, mutation, primary affected column or None for whole-frame/structural)
MUTATION_APIS = [
    ("setitem_existing", "df['a'] = 0", "a"),
    ("setitem_new", "df['z'] = df['b'] * 2", None),
    ("setitem_list_cols", "df[['a']] = 7", "a"),
    ("loc_setitem_col", "df.loc[:, 'a'] = 0", "a"),
    ("loc_setitem_cell", "df.loc[0, 'a'] = 99", "a"),
    ("loc_setitem_mask", "df.loc[df['c'] == 'x', 'a'] = -1", "a"),
    ("loc_setitem_new_row", "df.loc[3] = [4, 7.0, 'w']", None),
    ("iloc_setitem_cell", "df.iloc[0, 0] = 99", "a"),
    ("iloc_setitem_col", "df.iloc[:, 0] = 5", "a"),
    ("at_setitem", "df.at[0, 'a'] = 99", "a"),
    ("iat_setitem", "df.iat[0, 0] = 99", "a"),
    ("insert", "df.insert(0, 'z', 1)", None),
    ("delitem", "del df['a']", "a"),
    ("pop", "popped = df.pop('a')", "a"),
    ("drop_columns_inplace", "df.drop(columns=['a'], inplace=True)", "a"),
    ("drop_rows_inplace", "df.drop(index=[0], inplace=True)", None),
    ("rename_inplace", "df.rename(columns={'a': 'A'}, inplace=True)", "a"),
    ("fillna_inplace", "df.fillna(0, inplace=True)", "b"),
    ("dropna_inplace", "df.dropna(inplace=True)", None),
    ("replace_inplace", "df.replace({'x': 'q'}, inplace=True)", "c"),
    ("sort_values_inplace", "df.sort_values('a', ascending=False, inplace=True)", None),
    ("sort_index_inplace", "df.sort_index(ascending=False, inplace=True)", None),
    ("reset_index_inplace", "df.reset_index(inplace=True)", None),
    ("set_index_inplace", "df.set_index('c', inplace=True)", None),
    ("drop_duplicates_inplace", "df.drop_duplicates(subset=['c'], inplace=True)", None),
    ("columns_assign", "df.columns = ['A', 'B', 'C']", None),
    ("index_assign", "df.index = [10, 11, 12]", None),
    ("update", "df.update(pd.DataFrame({'a': [9]}))", "a"),
    ("eval_inplace", "df.eval('z = a + 1', inplace=True)", None),
    ("astype_via_setitem", "df['a'] = df['b'].fillna(0)", "a"),
    ("where_inplace", "df.where(df.notna(), 0, inplace=True)", None),
    ("series_setitem_via_column", "col = df['a']\ncol[0] = 100\ndf['a'] = col", "a"),
]


@pytest.mark.parametrize("mutation,col", _p(MUTATION_APIS))
def test_mutation_api_without_readers_is_sound(nb, mutation, col):
    """A mutation of df in a later cell, with no cell having read df in
    between, may be accepted (fresh rerun replays the same sequence) — but
    if accepted the notebook must be rerun consistent."""
    nb.cells(a=SETUP, b=mutation)
    nb.run("a").ok()
    r = nb.run("b")
    if r.status == "ok":
        nb.assert_rerun_consistent()
    else:
        r.rejected()


@pytest.mark.parametrize("mutation,col", _p(MUTATION_APIS))
def test_mutation_api_after_whole_frame_reader_rejected(nb, mutation, col):
    nb.cells(a=SETUP, b="snapshot = df.to_dict()", c=mutation)
    nb.run("a").ok()
    nb.run("b").ok()
    before = _fingerprint(nb)
    nb.run("c").rejected_any(*CONFLICT)
    assert _fingerprint(nb) == before, "mutation survived rollback"


@pytest.mark.parametrize("mutation,col", _p([m for m in MUTATION_APIS if m[2]]))
def test_mutation_api_after_affected_column_reader_rejected(nb, mutation, col):
    nb.cells(a=SETUP, b=f"seen = df[{col!r}].tolist()", c=mutation)
    nb.run("a").ok()
    nb.run("b").ok()
    before = _fingerprint(nb)
    nb.run("c").rejected_any(*CONFLICT)
    assert _fingerprint(nb) == before


@pytest.mark.parametrize("mutation,col", _p(MUTATION_APIS, {"reset_index_inplace": (
    "BUG: df.reset_index(inplace=True) reads the index and writes a new "
    "'index' column, but the read of the index is not recorded, so rerunning "
    "the cell is accepted and adds 'level_0', then fails.")}))
def test_mutation_api_twice_in_a_row(nb, mutation, col):
    """Rerunning a mutating cell must not compound its effect."""
    nb.cells(a=SETUP, b=mutation)
    nb.run("a").ok()
    first = nb.run("b")
    if first.status != "ok":
        return
    after_first = _fingerprint(nb)
    second = nb.run("b")
    if second.status == "ok":
        assert _fingerprint(nb) == after_first, "rerunning the mutation changed df again"
    else:
        assert _fingerprint(nb) == after_first, "rejected rerun was not rolled back"


# =============================================================================
# Non-mutating operations never write their input
# =============================================================================


PURE_OPS = [
    "df2 = df.assign(z=df['a'] * 2)",
    "df2 = df.sort_values('a')",
    "df2 = df.drop(columns=['a'])",
    "df2 = df.drop(index=[0])",
    "df2 = df.rename(columns={'a': 'A'})",
    "df2 = df.fillna(0)",
    "df2 = df.dropna()",
    "df2 = df.reset_index()",
    "df2 = df.set_index('c')",
    "df2 = df.replace({'x': 'q'})",
    "df2 = df.astype({'a': float})",
    "df2 = df[df['a'] > 1]",
    "df2 = df.copy()\ndf2['a'] = 0",
    "df2 = df.loc[:, ['a', 'b']]",
    "df2 = df.pivot_table(index='c', values='a', aggfunc='sum')",
    "df2 = df.melt(id_vars=['c'])",
    "df2 = pd.concat([df, df], ignore_index=True)",
    "df2 = df.merge(df[['c']].drop_duplicates(), on='c')",
    "df2 = df.groupby('c', as_index=False).agg(total=('a', 'sum'))",
    "df2 = df.T",
    "df2 = df.select_dtypes('number')",
    "df2 = df.sample(frac=1.0, random_state=0)",
    "df2 = df.apply(lambda col: col, axis=0)",
    "df2 = df.where(df.notna(), 0)",
    "df2 = df.head(2)",
]


@pytest.mark.parametrize("op", PURE_OPS)
def test_pure_operation_does_not_write_input(nb, op):
    nb.cells(a=SETUP, b="seen = df.to_dict()", c=op)
    nb.run("a").ok()
    nb.run("b").ok()
    before = _fingerprint(nb)
    r = nb.run("c").ok()
    assert "df" not in r.write_vars, r.describe()
    assert _fingerprint(nb) == before
    nb.assert_rerun_consistent()


@pytest.mark.parametrize("op", [
    pytest.param(op, marks=[pytest.mark.xfail(strict=True, reason=NON_STR_LABEL_BUG), pytest.mark.hangs_kernel])
    if op == "df2 = df.T" else op
    for op in PURE_OPS
])
def test_derived_frame_mutation_does_not_touch_input(nb, op):
    """Mutating a derived frame (copy-on-write) leaves df alone."""
    nb.cells(a=SETUP, b=op, c="seen = df.to_dict()", d="df2.iloc[0, 0] = -999")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.run("c").ok()
    before = _fingerprint(nb)
    r = nb.run("d")
    assert _fingerprint(nb) == before, "mutating df2 changed df\n" + r.describe()


# =============================================================================
# Column-level predicates and staleness
# =============================================================================


class TestColumnPredicates:

    def test_same_column_read_and_write_is_nrw(self, nb):
        nb.cells(a=SETUP, b="df['a'] = df['a'] + 1")
        nb.run("a").ok()
        nb.run("b").rejected_any(NRW, UM)
        assert nb.value("df['a'].tolist()") == [1, 2, 3]

    def test_read_one_column_write_another_is_fine(self, nb):
        nb.cells(a=SETUP, b="df['z'] = df['a'] + 1")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("b").ok()  # idempotent rerun
        nb.assert_rerun_consistent()

    def test_derived_column_chain_staleness(self, nb):
        nb.cells(a=SETUP, b="df['z'] = df['a'] * 2", c="total = int(df['z'].sum())")
        nb.run_all()
        nb.edit("b", "df['z'] = df['a'] * 3")
        nb.run("b").ok()
        assert "c" in nb.stale()
        nb.run("c").ok()
        assert nb.value("total") == 18
        nb.assert_rerun_consistent()

    def test_column_forward_contamination(self, nb):
        nb.cells(a=SETUP, b="r = int(df['a'].sum())", c="df['a'] = 0")
        nb.run("a").ok()
        nb.run("c").ok()
        nb.run("b").rejected(NRBW)

    def test_writer_of_unrelated_column_does_not_stale_reader(self, nb):
        nb.cells(a=SETUP, b="df['z'] = 1", c="r = df['a'].tolist()", d="df['b'] = 0.0")
        nb.run_all()
        assert nb.stale() == []
        nb.assert_rerun_consistent()

    def test_column_written_by_two_cells(self, nb):
        nb.cells(a=SETUP, b="df['z'] = 1", c="df['z'] = 2", d="r = df['z'].tolist()")
        nb.run_all()
        assert nb.value("r") == [2, 2, 2]
        nb.edit("b", "df['z'] = 5")
        nb.run("b").ok()
        nb.run_stale()
        assert nb.value("r") == [2, 2, 2]
        nb.assert_rerun_consistent()

    def test_rebinding_df_conflicts_with_column_reader(self, nb):
        nb.cells(a=SETUP, b="r = df['a'].tolist()", c="df = df.assign(a=0)")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(NRW, NWAR)

    def test_pipeline_of_fresh_frames_is_clean(self, nb):
        nb.cells(
            a=SETUP,
            b="clean = df.dropna()",
            c="feat = clean.assign(ratio=clean['b'] / clean['a'])",
            d="summary = feat.groupby('c')['ratio'].mean().round(6).to_dict()",
        )
        nb.run_all()
        nb.edit("b", "clean = df.fillna(1.0)")
        nb.run("b").ok()
        nb.run_stale()
        nb.assert_rerun_consistent()


# =============================================================================
# Aliases and views of DataFrames
# =============================================================================


class TestFrameAliasing:

    def test_mutation_through_alias(self, nb):
        nb.cells(a=SETUP + "\nalias = df", b="seen = df['a'].tolist()", c="alias['a'] = 0")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*CONFLICT)
        assert nb.value("df['a'].tolist()") == [1, 2, 3]
        assert nb.value("alias is df") is True

    def test_frames_in_container(self, nb):
        nb.cells(a=SETUP + "\nframes = {'main': df}", b="seen = df['a'].tolist()", c="frames['main']['a'] = 0")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*CONFLICT)
        assert nb.value("df['a'].tolist()") == [1, 2, 3]

    def test_frame_as_object_attribute(self, nb):
        nb.cells(a=SETUP + "\nclass H:\n    pass\nh = H()\nh.data = df",
                 b="seen = df['a'].tolist()", c="h.data.loc[0, 'a'] = 42")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*CONFLICT)
        assert nb.value("int(df.loc[0, 'a'])") == 1

    def test_column_series_extracted_then_mutated(self, nb):
        """Under copy-on-write, a column pulled into a variable is decoupled."""
        nb.cells(a=SETUP, b="s = df['a']", c="seen = df['a'].tolist()", d="s.iloc[0] = 50")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").ok()
        r = nb.run("d")
        assert nb.value("df['a'].tolist()") == [1, 2, 3]
        # d mutates s, which b produced: a mutation of an earlier cell's value.
        r.rejected_any(*CONFLICT)


# =============================================================================
# Series, Index and special dtypes
# =============================================================================


SERIES_MUTATIONS = [
    "s[0] = 99",
    "s.iloc[0] = 99",
    "s.loc[0] = 99",
    "s.at[0] = 99",
    "s.sort_values(inplace=True)",
    "s.fillna(0, inplace=True)",
    "s.name = 'renamed'",
    "s.index = [5, 6, 7]",
    "s.drop(0, inplace=True)",
    "s.rename(index={0: 10}, inplace=True)",
    "s.update(pd.Series([7.0], index=[1]))",
]


@pytest.mark.parametrize("mutation", SERIES_MUTATIONS)
def test_series_mutation_rejected_and_rolled_back(nb, mutation):
    nb.cells(a="import pandas as pd\nimport numpy as np\ns = pd.Series([3.0, np.nan, 1.0], name='s')",
             b="seen = s.tolist()", c=mutation)
    nb.run("a").ok()
    nb.run("b").ok()
    before = nb.eval("(s.tolist().__repr__(), s.index.tolist(), s.name, str(s.dtype))")
    nb.run("c").rejected_any(*CONFLICT)
    assert nb.eval("(s.tolist().__repr__(), s.index.tolist(), s.name, str(s.dtype))") == before


DTYPE_FRAMES = [
    ("categorical", "df = pd.DataFrame({'a': pd.Categorical(['x', 'y', 'x'])})", "df.loc[0, 'a'] = 'y'"),
    ("datetime", "df = pd.DataFrame({'a': pd.to_datetime(['2020-01-01', '2020-01-02'])})", "df.loc[0, 'a'] = pd.Timestamp('1999-01-01')"),
    ("datetime_tz", "df = pd.DataFrame({'a': pd.date_range('2020', periods=2, tz='UTC')})", "df.loc[0, 'a'] = pd.Timestamp('1999-01-01', tz='UTC')"),
    ("timedelta", "df = pd.DataFrame({'a': pd.to_timedelta([1, 2], unit='D')})", "df.loc[0, 'a'] = pd.Timedelta(days=9)"),
    ("nullable_int", "df = pd.DataFrame({'a': pd.array([1, None, 3], dtype='Int64')})", "df.loc[1, 'a'] = 2"),
    ("string_dtype", "df = pd.DataFrame({'a': pd.array(['x', None], dtype='string')})", "df.loc[1, 'a'] = 'z'"),
    ("boolean", "df = pd.DataFrame({'a': [True, False]})", "df.loc[0, 'a'] = False"),
    ("float_nan", "df = pd.DataFrame({'a': [1.0, float('nan')]})", "df.loc[1, 'a'] = 2.0"),
    ("object_mixed", "df = pd.DataFrame({'a': [1, 'two', 3.0]}, dtype=object)", "df.loc[0, 'a'] = 'one'"),
    ("object_lists", "df = pd.DataFrame({'a': [[1], [2]]})", "df.loc[0, 'a'].append(5)"),
    ("object_dicts", "df = pd.DataFrame({'a': [{'k': 1}, {'k': 2}]})", "df.loc[0, 'a']['k'] = 9"),
    ("multiindex_rows", "df = pd.DataFrame({'a': [1, 2]}, index=pd.MultiIndex.from_tuples([('x', 1), ('y', 2)]))", "df.loc[('x', 1), 'a'] = 9"),
    ("multiindex_cols", "df = pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples([('a', 'p'), ('a', 'q')]))", "df[('a', 'p')] = 9"),
    ("int_column_labels", "df = pd.DataFrame({0: [1, 2], 1: [3, 4]})", "df[0] = 9"),
    ("duplicate_column_labels", "df = pd.DataFrame([[1, 2]], columns=['a', 'a'])", "df.iloc[0, 0] = 9"),
    ("empty_frame", "df = pd.DataFrame({'a': []})", "df.loc[0, 'a'] = 1"),
    ("complex", "df = pd.DataFrame({'a': [1+2j, 3j]})", "df.loc[0, 'a'] = 0j"),
    ("period", "df = pd.DataFrame({'a': pd.period_range('2020-01', periods=2, freq='M')})", "df.loc[0, 'a'] = pd.Period('1999-01', freq='M')"),
    ("interval", "df = pd.DataFrame({'a': pd.interval_range(0, 2)})", "df.loc[0, 'a'] = pd.Interval(5, 6)"),
    ("sparse", "df = pd.DataFrame({'a': pd.arrays.SparseArray([0, 0, 1])})", "df['a'] = pd.arrays.SparseArray([1, 0, 1])"),
]


_LABEL_HANGS = {"int_column_labels": (NON_STR_LABEL_BUG, True), "multiindex_cols": (NON_STR_LABEL_BUG, True)}


@pytest.mark.parametrize("setup,mutation", _p(DTYPE_FRAMES, _LABEL_HANGS))
def test_special_dtype_mutation_detected(nb, setup, mutation):
    nb.cells(a="import pandas as pd\n" + setup, b="seen = repr(df)", c=mutation)
    nb.run("a").ok()
    nb.run("b").ok()
    before = nb.eval("repr(df) + str(df.dtypes.to_dict())")
    nb.run("c").rejected_any(*CONFLICT)
    assert nb.eval("repr(df) + str(df.dtypes.to_dict())") == before


@pytest.mark.parametrize("setup,mutation", _p(DTYPE_FRAMES, _LABEL_HANGS))
def test_special_dtype_untouched_is_not_a_change(nb, setup, mutation):
    """Reading (not writing) a frame of every dtype must not register as a
    mutation (NaN/NaT/NA equality, object identity, etc.)."""
    nb.cells(a="import pandas as pd\n" + setup, b="seen = repr(df)", c="seen2 = repr(df)")
    nb.run_all()
    nb.run("b").ok()
    nb.assert_rerun_consistent()


def test_groupby_object_stored_in_variable(nb):
    nb.cells(a=SETUP, b="g = df.groupby('c')", c="r = g['a'].sum().to_dict()")
    nb.run_all()
    nb.assert_rerun_consistent()


def test_chained_assignment_is_a_no_op_under_copy_on_write(nb):
    """`df['a'][0] = v` never reaches df under copy-on-write: whatever the
    kernel reports, df must be unchanged and the notebook sound."""
    nb.cells(a=SETUP, b="df['a'][0] = 100")
    nb.run("a").ok()
    r = nb.run("b")
    assert nb.value("df['a'].tolist()") == [1, 2, 3]
    if r.status == "ok":
        nb.assert_rerun_consistent()


# =============================================================================
# File I/O (virtual filesystem tracking)
# =============================================================================


class TestFiles:

    def test_csv_write_then_read_dependency(self, nb):
        nb.cells(a=SETUP, b="df.to_csv('data.csv', index=False)", c="back = pd.read_csv('data.csv')")
        nb.run_all()
        rb, rc = nb.history[-2], nb.history[-1]
        assert any(w.startswith("file:") for w in rb.writes), rb.describe()
        assert any(x.startswith("file:") for x in rc.reads), rc.describe()
        nb.assert_rerun_consistent()

    def test_file_rewrite_stales_reader(self, nb):
        nb.cells(a="with open('n.txt', 'w') as f:\n    f.write('1')", b="with open('n.txt') as f:\n    n = int(f.read())")
        nb.run_all()
        nb.edit("a", "with open('n.txt', 'w') as f:\n    f.write('2')")
        nb.run("a").ok()
        assert "b" in nb.stale()
        nb.run("b").ok()
        assert nb.value("n") == 2
        nb.assert_rerun_consistent()

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: _check_forward_contamination replaces a later cell's stored "
        "writes with diff-derived ones whenever it has typed changes; File "
        "locations never appear in a namespace diff (only module locs are "
        "added back), so reading a file that a later cell writes is accepted."))
    def test_file_read_before_later_writer(self, nb):
        nb.cells(a="with open('n.txt') as f:\n    n = f.read()", b="with open('n.txt', 'w') as f:\n    f.write('1')")
        nb.run("b").ok()
        nb.run("a").rejected(NRBW)

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: open(path, 'a') is recorded as a pure file write; appending "
        "depends on the existing content, so rerunning the cell compounds "
        "('abb') and is accepted."))
    def test_append_to_file_is_read_and_write(self, nb):
        nb.cells(a="with open('log.txt', 'w') as f:\n    f.write('a')", b="with open('log.txt', 'a') as f:\n    f.write('b')")
        nb.run("a").ok()
        r = nb.run("b")
        # Appending reads the existing content implicitly: rerunning b grows the file.
        if r.status == "ok":
            nb.run("b")
            assert nb.value("open('log.txt').read()") == "ab" or nb.stale(), "append compounded on rerun"
        else:
            r.rejected()

    def test_rejected_cell_file_write_rolled_back(self, nb):
        nb.cells(a="x = 1\nwith open('o.txt', 'w') as f:\n    f.write('orig')",
                 b="with open('o.txt', 'w') as f:\n    f.write('new')\nx = x + 1")
        nb.run("a").ok()
        nb.run("b").rejected(NRW)
        assert nb.value("open('o.txt').read()") == "orig"

    def test_error_cell_file_write_rolled_back(self, nb):
        nb.cells(a="with open('o.txt', 'w') as f:\n    f.write('orig')",
                 b="with open('o.txt', 'w') as f:\n    f.write('new')\n1/0")
        nb.run("a").ok()
        nb.run("b").python_error("ZeroDivisionError")
        assert nb.value("open('o.txt').read()") == "orig"

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: pandas' to_parquet calls os.path.isdir(path) before writing "
        "(pandas/io/parquet.py:136) and the VFS records isdir/exists/stat as a "
        "read of that path, so every to_parquet(file) is rejected as "
        "NO_READ_AND_WRITE on its own output. (Previously hidden by the "
        "DataFrameProvenance TypeError, fixed by removing provenance.)"))
    def test_parquet_roundtrip(self, nb):
        nb.cells(a=SETUP, b="df.to_parquet('d.parquet')", c="back = pd.read_parquet('d.parquet')")
        nb.run_all()
        nb.assert_rerun_consistent()

    def test_tracking_leaves_attrs_alone(self, nb):
        # attrs are user metadata: tracking must add nothing to them, so
        # concat (which keeps attrs only when all inputs' attrs are equal)
        # and parquet round-trips preserve the user's own. Regression: a
        # DataFrameProvenance object once lived in df.attrs, which made every
        # to_parquet() raise TypeError and concat drop user attrs. The parquet
        # write goes to a buffer to stay clear of the isdir-read bug above.
        nb.cells(a=SETUP + "\ndf.attrs['units'] = 'm'\ndf2 = df.copy()",
                 b="keys = sorted(df.attrs)\nboth = dict(pd.concat([df, df2]).attrs)",
                 c="import io\nbuf = io.BytesIO()\ndf.to_parquet(buf)\n"
                   "back = dict(pd.read_parquet(io.BytesIO(buf.getvalue())).attrs)")
        nb.run_all()
        assert nb.value("keys") == ["units"]
        assert nb.value("both") == {"units": "m"}
        assert nb.value("back") == {"units": "m"}
        nb.assert_rerun_consistent()

    def test_os_remove_is_file_write(self, nb):
        nb.cells(a="with open('t.txt', 'w') as f:\n    f.write('x')", b="import os\nexists = os.path.exists('t.txt')",
                 c="os.remove('t.txt')")
        nb.run("a").ok()
        nb.run("b").ok()
        r = nb.run("c")
        # c deletes a file whose existence b observed.
        r.rejected()
