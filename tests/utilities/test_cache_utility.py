"""Tests for add_sites_to_cache and the shared cache helpers."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

import standard_evaluator as se
from standard_evaluator.utilities.cache_utility import (
    _find_new_sites,
    _get_cache_dtypes,
    _prepare_sites,
)

TABLE = "Design_Data"


@pytest.fixture
def opt_problem() -> se.OptProblem:
    return se.OptProblem(
        name="cache_utility_problem",
        variables=[
            se.FloatVariable(name="x", bounds=(-10.0, 10.0)),
            se.IntVariable(name="n", bounds=(0, 10)),
            se.CategoricalVariable(name="mode", bounds=["a", "b"]),
        ],
        responses=[
            se.FloatVariable(name="f", bounds=(-np.inf, np.inf)),
            se.IntVariable(name="cnt", bounds=(-1000, 1000)),
            se.CategoricalVariable(name="label", bounds=["lo", "hi"]),
        ],
        objectives=["f"],
        constraints=[],
    )


@pytest.fixture
def known_sites() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [1.0, 2.0, -3.0],
            "n": [1, 2, 3],
            "mode": ["a", "b", "a"],
            "f": [2.0, 4.0, 0.0],
            "cnt": [2, 4, 6],
            "label": ["hi", "hi", "lo"],
        }
    )


@pytest.fixture
def db(tmp_path) -> str:
    return str(tmp_path / "cache.db")


def _read_table(db_name: str, table: str = TABLE) -> pd.DataFrame:
    connection = sqlite3.connect(db_name)
    try:
        return pd.read_sql(f"SELECT * FROM {table}", connection)
    finally:
        connection.close()


def _table_names(db_name: str) -> list:
    connection = sqlite3.connect(db_name)
    try:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        return [row[0] for row in rows]
    finally:
        connection.close()


class TestAddSitesToCache:
    def test_writes_rows_and_returns_count(self, opt_problem, known_sites, db):
        added = se.utilities.add_sites_to_cache(known_sites, opt_problem, db)

        assert added == 3
        table = _read_table(db)
        assert list(table.columns) == ["x", "n", "mode", "f", "cnt", "label"]
        assert table["x"].tolist() == [1.0, 2.0, -3.0]
        assert table["n"].tolist() == [1, 2, 3]
        assert table["mode"].tolist() == ["a", "b", "a"]
        assert table["cnt"].tolist() == [2, 4, 6]
        assert table["label"].tolist() == ["hi", "hi", "lo"]

    def test_is_exported_from_utilities(self):
        assert "add_sites_to_cache" in se.utilities.__all__

    def test_second_call_adds_nothing(self, opt_problem, known_sites, db):
        assert se.utilities.add_sites_to_cache(known_sites, opt_problem, db) == 3
        assert se.utilities.add_sites_to_cache(known_sites, opt_problem, db) == 0
        assert len(_read_table(db)) == 3

    def test_custom_table_name(self, opt_problem, known_sites, db):
        se.utilities.add_sites_to_cache(known_sites, opt_problem, db, table_name="my_table")
        assert _table_names(db) == ["my_table"]

    def test_appends_to_existing_table(self, opt_problem, known_sites, db):
        se.utilities.add_sites_to_cache(known_sites.iloc[:2], opt_problem, db)
        added = se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        assert added == 1
        assert len(_read_table(db)) == 3

    def test_extra_columns_are_ignored_and_input_is_unchanged(
        self, opt_problem, known_sites, db
    ):
        sites = known_sites.copy()
        sites["misc"] = ["p", "q", "r"]
        before = sites.copy(deep=True)

        se.utilities.add_sites_to_cache(sites, opt_problem, db)

        assert "misc" not in _read_table(db).columns
        pd.testing.assert_frame_equal(sites, before)

    def test_nonzero_index_is_accepted(self, opt_problem, known_sites, db):
        sites = known_sites.copy()
        sites.index = [10, 20, 30]
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db) == 3


class TestValidation:
    @pytest.mark.parametrize("bad", [None, [1, 2], {"x": [1.0]}, np.zeros((2, 6))])
    def test_non_dataframe_raises_type_error(self, opt_problem, db, bad):
        with pytest.raises(TypeError, match="DataFrame"):
            se.utilities.add_sites_to_cache(bad, opt_problem, db)

    @pytest.mark.parametrize("column", ["x", "n", "mode", "f", "cnt", "label"])
    def test_missing_column_raises_value_error(
        self, opt_problem, known_sites, db, column
    ):
        with pytest.raises(ValueError, match=column):
            se.utilities.add_sites_to_cache(known_sites.drop(columns=[column]), opt_problem, db)

    def test_non_integer_in_int_variable(self, opt_problem, known_sites, db):
        known_sites["n"] = [1.0, 2.5, 3.0]
        with pytest.raises(ValueError, match="non-integer"):
            se.utilities.add_sites_to_cache(known_sites, opt_problem, db)

    def test_non_integer_in_int_response(self, opt_problem, known_sites, db):
        known_sites["cnt"] = [2.0, 4.1, 6.0]
        with pytest.raises(ValueError, match="non-integer"):
            se.utilities.add_sites_to_cache(known_sites, opt_problem, db)

    def test_whole_floats_in_int_column_are_accepted(
        self, opt_problem, known_sites, db
    ):
        known_sites["n"] = [1.0, 2.0, 3.0]
        assert se.utilities.add_sites_to_cache(known_sites, opt_problem, db) == 3

    def test_unknown_category_in_variable(self, opt_problem, known_sites, db):
        known_sites["mode"] = ["a", "zzz", "a"]
        with pytest.raises(ValueError, match="zzz"):
            se.utilities.add_sites_to_cache(known_sites, opt_problem, db)

    def test_unknown_category_in_response(self, opt_problem, known_sites, db):
        known_sites["label"] = ["hi", "medium", "lo"]
        with pytest.raises(ValueError, match="medium"):
            se.utilities.add_sites_to_cache(known_sites, opt_problem, db)

    def test_non_numeric_in_float_column(self, opt_problem, known_sites, db):
        known_sites["x"] = ["1.0", "abc", "3.0"]
        with pytest.raises(ValueError, match="'x'"):
            se.utilities.add_sites_to_cache(known_sites, opt_problem, db)

    @pytest.mark.parametrize("column", ["x", "n", "mode"])
    def test_variable_nan_raises_value_error(
        self, opt_problem, known_sites, db, column
    ):
        known_sites[column] = known_sites[column].astype(object)
        known_sites.loc[1, column] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            se.utilities.add_sites_to_cache(known_sites, opt_problem, db)

    def test_invalid_table_name(self, opt_problem, known_sites, db):
        with pytest.raises(ValueError, match="table name"):
            se.utilities.add_sites_to_cache(
                known_sites, opt_problem, db, table_name="t; DROP TABLE x"
            )

    @pytest.mark.parametrize("where", ["variable", "response"])
    def test_string_type_raises_value_error(self, db, where):
        text = se.StringVariable(name="s")
        scalar_var = se.FloatVariable(name="x", bounds=(-1.0, 1.0))
        scalar_resp = se.FloatVariable(name="f", bounds=(-np.inf, np.inf))
        if where == "variable":
            variables, responses = [scalar_var, text], [scalar_resp]
        else:
            variables, responses = [scalar_var], [scalar_resp, text]
        problem = se.OptProblem(
            name="string_problem",
            variables=variables,
            responses=responses,
            objectives=["f"],
            constraints=[],
        )
        sites = pd.DataFrame({"x": [0.0], "f": [1.0], "s": ["text"]})
        with pytest.raises(ValueError, match="class_type"):
            se.utilities.add_sites_to_cache(sites, problem, db)

    def test_existing_table_with_different_columns(self, opt_problem, known_sites, db):
        connection = sqlite3.connect(db)
        connection.execute(f"CREATE TABLE {TABLE} (a REAL, b REAL)")
        connection.commit()
        connection.close()

        with pytest.raises(ValueError, match="columns"):
            se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        assert len(_read_table(db)) == 0

    def test_failed_check_writes_nothing(self, opt_problem, known_sites, db):
        # First two rows are valid, the last row has an unknown category
        known_sites.loc[2, "label"] = "bad"
        with pytest.raises(ValueError):
            se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        # No table is created and so no rows are written
        assert _table_names(db) == []

    def test_failed_check_leaves_existing_rows(self, opt_problem, known_sites, db):
        se.utilities.add_sites_to_cache(known_sites.iloc[:1], opt_problem, db)
        bad = known_sites.copy()
        bad["n"] = [1.0, 2.0, 2.5]
        with pytest.raises(ValueError):
            se.utilities.add_sites_to_cache(bad, opt_problem, db)
        assert len(_read_table(db)) == 1


class TestDuplicates:
    def test_duplicate_within_dataframe_keeps_first(self, opt_problem, db):
        sites = pd.DataFrame(
            {
                "x": [1.0, 1.0 + 1e-10, 5.0],
                "n": [1, 1, 1],
                "mode": ["a", "a", "a"],
                "f": [10.0, 99.0, 20.0],
                "cnt": [1, 2, 3],
                "label": ["hi", "lo", "hi"],
            }
        )
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db) == 2
        table = _read_table(db)
        assert table["f"].tolist() == [10.0, 20.0]

    def test_duplicate_of_cached_site_is_skipped(self, opt_problem, known_sites, db):
        se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        again = known_sites.iloc[[0]].copy()
        again["x"] = again["x"] + 1e-10
        again["f"] = 123.0
        assert se.utilities.add_sites_to_cache(again, opt_problem, db) == 0
        assert _read_table(db)["f"].tolist() == [2.0, 4.0, 0.0]

    def test_different_category_is_not_a_duplicate(self, opt_problem, db):
        sites = pd.DataFrame(
            {
                "x": [1.0, 1.0],
                "n": [1, 1],
                "mode": ["a", "b"],
                "f": [1.0, 2.0],
                "cnt": [1, 2],
                "label": ["hi", "lo"],
            }
        )
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db) == 2

    def test_different_int_value_is_not_a_duplicate(self, opt_problem, db):
        sites = pd.DataFrame(
            {
                "x": [1.0, 1.0],
                "n": [1, 2],
                "mode": ["a", "a"],
                "f": [1.0, 2.0],
                "cnt": [1, 2],
                "label": ["hi", "lo"],
            }
        )
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db) == 2

    def test_delta_controls_duplicates(self, opt_problem, db):
        sites = pd.DataFrame(
            {
                "x": [1.0, 1.4, 3.0],
                "n": [1, 1, 1],
                "mode": ["a", "a", "a"],
                "f": [1.0, 2.0, 3.0],
                "cnt": [1, 2, 3],
                "label": ["hi", "lo", "hi"],
            }
        )
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db, delta=0.5) == 2
        assert _read_table(db)["x"].tolist() == [1.0, 3.0]

    def test_distance_uses_float_and_int_variables_together(self, opt_problem, db):
        # x differs by 0.3 and n differs by 1: the distance is sqrt(0.09 + 1) > 0.4
        sites = pd.DataFrame(
            {
                "x": [0.0, 0.3],
                "n": [1, 2],
                "mode": ["a", "a"],
                "f": [1.0, 2.0],
                "cnt": [1, 2],
                "label": ["hi", "lo"],
            }
        )
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db, delta=0.4) == 2

    def test_close_float_values_with_equal_int_are_duplicates(self, opt_problem, db):
        sites = pd.DataFrame(
            {
                "x": [0.0, 0.3],
                "n": [1, 1],
                "mode": ["a", "a"],
                "f": [1.0, 2.0],
                "cnt": [1, 2],
                "label": ["hi", "lo"],
            }
        )
        # Same n, so only x differs: 0.3 < 0.4 is a duplicate
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db, delta=0.4) == 1


class TestNanResponses:
    def test_nan_responses_are_written(self, opt_problem, known_sites, db):
        known_sites["f"] = [np.nan, 4.0, 0.0]
        known_sites["cnt"] = pd.array([2, pd.NA, 6], dtype="Int64")
        known_sites["label"] = ["hi", "hi", None]

        assert se.utilities.add_sites_to_cache(known_sites, opt_problem, db) == 3

        table = _read_table(db)
        assert np.isnan(table.loc[0, "f"])
        assert pd.isna(table.loc[1, "cnt"])
        assert pd.isna(table.loc[2, "label"])


class TestHelpers:
    def test_cache_dtypes(self, opt_problem):
        dtypes = _get_cache_dtypes(opt_problem)
        assert list(dtypes) == ["x", "n", "mode", "f", "cnt", "label"]
        assert dtypes["x"] == "float64"
        assert dtypes["n"] == "Int64"
        assert isinstance(dtypes["mode"], pd.CategoricalDtype)
        assert list(dtypes["mode"].categories) == ["a", "b"]
        assert dtypes["mode"].ordered

    def test_prepare_sites_converts_dtypes(self, opt_problem, known_sites):
        prepared = _prepare_sites(
            known_sites, opt_problem, _get_cache_dtypes(opt_problem)
        )
        assert str(prepared["n"].dtype) == "Int64"
        assert str(prepared["x"].dtype) == "float64"
        assert isinstance(prepared["mode"].dtype, pd.CategoricalDtype)

    def test_find_new_sites_marks_first_duplicate_only(self, opt_problem):
        dtypes = _get_cache_dtypes(opt_problem)
        sites = pd.DataFrame(
            {
                "x": [0.0, 0.0, 1.0],
                "n": [1, 1, 1],
                "mode": ["a", "a", "a"],
                "f": [0.0, 0.0, 0.0],
                "cnt": [0, 0, 0],
                "label": ["lo", "lo", "lo"],
            }
        )
        prepared = _prepare_sites(sites, opt_problem, dtypes)
        empty_cache = pd.DataFrame(
            {name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()}
        )
        mask = _find_new_sites(prepared, empty_cache, ["x", "n"], ["mode"], 1e-8)
        assert mask.tolist() == [True, False, True]


def _read_rows_with_rowid(db_name: str, table: str = TABLE) -> pd.DataFrame:
    connection = sqlite3.connect(db_name)
    try:
        return pd.read_sql(f"SELECT rowid AS rid, * FROM {table} ORDER BY rowid", connection)
    finally:
        connection.close()


class TestOverwrite:
    def test_default_keeps_cached_responses(self, opt_problem, known_sites, db):
        se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        changed = known_sites.copy()
        changed["f"] = [100.0, 200.0, 300.0]
        assert se.utilities.add_sites_to_cache(changed, opt_problem, db) == 0
        assert _read_table(db)["f"].tolist() == [2.0, 4.0, 0.0]

    def test_overwrite_replaces_responses_of_cached_sites(
        self, opt_problem, known_sites, db
    ):
        se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        before = _read_rows_with_rowid(db)
        changed = known_sites.iloc[[1]].copy()
        changed["f"] = 99.0
        changed["cnt"] = 77
        changed["label"] = "lo"

        assert se.utilities.add_sites_to_cache(changed, opt_problem, db, overwrite=True) == 1

        after = _read_rows_with_rowid(db)
        assert len(after) == 3
        # The same row was changed: rowid and variable values are kept
        assert after["rid"].tolist() == before["rid"].tolist()
        assert after["x"].tolist() == before["x"].tolist()
        assert after.loc[1, ["f", "cnt", "label"]].tolist() == [99.0, 77, "lo"]
        # The other rows are unchanged
        assert after.loc[[0, 2], ["f", "cnt", "label"]].equals(
            before.loc[[0, 2], ["f", "cnt", "label"]]
        )

    def test_overwrite_keeps_variable_values_of_the_cached_site(
        self, opt_problem, known_sites, db
    ):
        se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        close = known_sites.iloc[[0]].copy()
        close["x"] = close["x"] + 1e-10
        close["f"] = 5.0
        assert se.utilities.add_sites_to_cache(close, opt_problem, db, overwrite=True) == 1
        table = _read_table(db)
        assert table.loc[0, "x"] == 1.0
        assert table.loc[0, "f"] == 5.0

    def test_overwrite_with_nan_response(self, opt_problem, known_sites, db):
        se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        changed = known_sites.iloc[[0]].copy()
        changed["f"] = np.nan
        changed["cnt"] = pd.array([pd.NA], dtype="Int64")
        changed["label"] = None
        assert se.utilities.add_sites_to_cache(changed, opt_problem, db, overwrite=True) == 1
        row = _read_table(db).iloc[0]
        assert pd.isna(row["f"]) and pd.isna(row["cnt"]) and pd.isna(row["label"])

    def test_mixed_new_and_overwritten_sites(self, opt_problem, known_sites, db):
        se.utilities.add_sites_to_cache(known_sites.iloc[:2], opt_problem, db)
        changed = known_sites.copy()
        changed["f"] = [10.0, 20.0, 30.0]
        # Two cached sites are overwritten and one site is new
        assert se.utilities.add_sites_to_cache(changed, opt_problem, db, overwrite=True) == 3
        assert _read_table(db)["f"].tolist() == [10.0, 20.0, 30.0]

    def test_last_duplicate_wins_with_overwrite(self, opt_problem, db):
        sites = pd.DataFrame(
            {
                "x": [1.0, 1.0 + 1e-10, 5.0],
                "n": [1, 1, 1],
                "mode": ["a", "a", "a"],
                "f": [10.0, 99.0, 20.0],
                "cnt": [1, 2, 3],
                "label": ["hi", "lo", "hi"],
            }
        )
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db, overwrite=True) == 2
        table = _read_table(db)
        assert table["f"].tolist() == [99.0, 20.0]
        assert table["cnt"].tolist() == [2, 3]
        assert table["label"].tolist() == ["lo", "hi"]
        # The variable values of the first duplicate are kept
        assert table["x"].tolist() == [1.0, 5.0]

    def test_first_duplicate_wins_without_overwrite(self, opt_problem, db):
        sites = pd.DataFrame(
            {
                "x": [1.0, 1.0],
                "n": [1, 1],
                "mode": ["a", "a"],
                "f": [10.0, 99.0],
                "cnt": [1, 2],
                "label": ["hi", "lo"],
            }
        )
        assert se.utilities.add_sites_to_cache(sites, opt_problem, db) == 1
        assert _read_table(db)["f"].tolist() == [10.0]

    def test_duplicate_of_cached_site_in_the_same_call_last_wins(
        self, opt_problem, known_sites, db
    ):
        se.utilities.add_sites_to_cache(known_sites.iloc[:1], opt_problem, db)
        twice = pd.concat([known_sites.iloc[[0]]] * 2, ignore_index=True)
        twice["f"] = [11.0, 12.0]
        assert se.utilities.add_sites_to_cache(twice, opt_problem, db, overwrite=True) == 1
        assert _read_table(db)["f"].tolist() == [12.0]

    def test_overwrite_with_a_new_category_is_checked(
        self, opt_problem, known_sites, db
    ):
        se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        bad = known_sites.iloc[[0]].copy()
        bad["label"] = "unknown"
        with pytest.raises(ValueError, match="unknown"):
            se.utilities.add_sites_to_cache(bad, opt_problem, db, overwrite=True)
        assert _read_table(db)["label"].tolist() == ["hi", "hi", "lo"]

    def test_rows_stay_in_place_after_overwrite_and_insert(
        self, opt_problem, known_sites, db
    ):
        se.utilities.add_sites_to_cache(known_sites.iloc[:2], opt_problem, db)
        again = known_sites.copy()
        again["f"] = [7.0, 8.0, 9.0]
        se.utilities.add_sites_to_cache(again, opt_problem, db, overwrite=True)
        table = _read_rows_with_rowid(db)
        assert table["rid"].tolist() == [1, 2, 3]
        assert table["x"].tolist() == [1.0, 2.0, -3.0]


class TestDropNa:
    @staticmethod
    def _fill(opt_problem, known_sites, db):
        sites = known_sites.copy()
        # Row 0: one response missing. Row 1: all responses missing. Row 2: complete
        sites["f"] = [np.nan, np.nan, 0.0]
        sites["cnt"] = pd.array([2, pd.NA, 6], dtype="Int64")
        sites["label"] = ["hi", None, "lo"]
        se.utilities.add_sites_to_cache(sites, opt_problem, db)

    def test_any_drops_sites_with_at_least_one_missing_response(
        self, opt_problem, known_sites, db
    ):
        self._fill(opt_problem, known_sites, db)
        assert se.utilities.drop_na_sites_from_cache(opt_problem, db) == 2
        table = _read_table(db)
        assert table["x"].tolist() == [-3.0]

    def test_all_drops_only_sites_with_all_responses_missing(
        self, opt_problem, known_sites, db
    ):
        self._fill(opt_problem, known_sites, db)
        assert se.utilities.drop_na_sites_from_cache(opt_problem, db, how="all") == 1
        assert _read_table(db)["x"].tolist() == [1.0, -3.0]

    def test_nothing_to_drop(self, opt_problem, known_sites, db):
        se.utilities.add_sites_to_cache(known_sites, opt_problem, db)
        assert se.utilities.drop_na_sites_from_cache(opt_problem, db) == 0
        assert len(_read_table(db)) == 3

    def test_missing_table_returns_zero(self, opt_problem, db):
        assert se.utilities.drop_na_sites_from_cache(opt_problem, db) == 0

    def test_other_table_name(self, opt_problem, known_sites, db):
        sites = known_sites.copy()
        sites["f"] = np.nan
        se.utilities.add_sites_to_cache(sites, opt_problem, db, table_name="other")
        assert se.utilities.drop_na_sites_from_cache(opt_problem, db, table_name="other") == 3
        assert len(_read_table(db, "other")) == 0

    @pytest.mark.parametrize("how", ["some", "ANY", "", None])
    def test_invalid_how_raises(self, opt_problem, db, how):
        with pytest.raises(ValueError, match="how"):
            se.utilities.drop_na_sites_from_cache(opt_problem, db, how=how)

    def test_table_with_different_columns_raises(self, opt_problem, db):
        connection = sqlite3.connect(db)
        connection.execute(f"CREATE TABLE {TABLE} (a REAL)")
        connection.commit()
        connection.close()
        with pytest.raises(ValueError, match="columns"):
            se.utilities.drop_na_sites_from_cache(opt_problem, db)

    def test_exported_from_utilities(self):
        assert "drop_na_sites_from_cache" in se.utilities.__all__

    def test_rows_that_remain_keep_their_rowid(self, opt_problem, known_sites, db):
        self._fill(opt_problem, known_sites, db)
        se.utilities.drop_na_sites_from_cache(opt_problem, db, how="all")
        assert _read_rows_with_rowid(db)["rid"].tolist() == [1, 3]


class TestArrays:
    @staticmethod
    def _problem():
        return se.OptProblem(
            name="cache_arrays",
            variables=[
                se.FloatVariable(name="x", bounds=(-10.0, 10.0)),
                se.ArrayVariable(name="arr", shape=(2, 2), bounds=(-10.0, 10.0)),
            ],
            responses=[
                se.FloatVariable(name="f", bounds=(-np.inf, np.inf)),
                se.ArrayVariable(name="vec", shape=(2,), bounds=(-np.inf, np.inf)),
            ],
            objectives=["f"],
            constraints=[],
        )

    @staticmethod
    def _sites(n=3):
        return pd.DataFrame(
            {
                "x": [float(i) for i in range(n)],
                "arr": [np.full((2, 2), float(i)) for i in range(n)],
                "f": [float(i) * 10 for i in range(n)],
                "vec": [np.array([i, i + 0.5]) for i in range(n)],
            }
        )

    def test_dtypes_have_a_column_for_each_element(self):
        dtypes = _get_cache_dtypes(self._problem())
        assert list(dtypes) == [
            "x", "arr[0,0]", "arr[0,1]", "arr[1,0]", "arr[1,1]", "f", "vec[0]", "vec[1]",
        ]
        assert all(dtype == "float64" for dtype in dtypes.values())

    def test_arrays_are_stored_unrolled(self, db):
        problem = self._problem()
        assert se.utilities.add_sites_to_cache(self._sites(), problem, db) == 3
        table = _read_table(db)
        assert list(table.columns) == [
            "x", "arr[0,0]", "arr[0,1]", "arr[1,0]", "arr[1,1]", "f", "vec[0]", "vec[1]",
        ]
        assert table.loc[2, "arr[1,1]"] == 2.0
        assert table.loc[2, "vec[1]"] == 2.5

    def test_sites_with_a_column_for_each_element_are_accepted(self, db):
        problem = self._problem()
        flat = _prepare_sites(
            self._sites(), problem, _get_cache_dtypes(problem)
        )
        assert se.utilities.add_sites_to_cache(flat, problem, db) == 3

    def test_wrong_number_of_elements_raises(self, db):
        problem = self._problem()
        sites = self._sites()
        sites.at[1, "vec"] = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="vec"):
            se.utilities.add_sites_to_cache(sites, problem, db)
        assert _table_names(db) == []

    def test_array_element_decides_duplicates(self, db):
        problem = self._problem()
        se.utilities.add_sites_to_cache(self._sites(1), problem, db)
        other = self._sites(1)
        other.at[0, "arr"] = np.array([[0.0, 0.0], [0.0, 0.5]])
        other["f"] = 77.0
        assert se.utilities.add_sites_to_cache(other, problem, db) == 1
        assert len(_read_table(db)) == 2

    def test_overwrite_array_response(self, db):
        problem = self._problem()
        se.utilities.add_sites_to_cache(self._sites(), problem, db)
        changed = self._sites(3).iloc[[1]].copy()
        changed.at[1, "vec"] = np.array([40.0, 50.0])
        assert se.utilities.add_sites_to_cache(changed, problem, db, overwrite=True) == 1
        table = _read_table(db)
        assert table.loc[1, ["vec[0]", "vec[1]"]].tolist() == [40.0, 50.0]
        assert table.loc[0, ["vec[0]", "vec[1]"]].tolist() == [0.0, 0.5]

    def test_drop_na_counts_array_elements(self, db):
        problem = self._problem()
        sites = self._sites()
        sites.at[0, "vec"] = np.array([np.nan, 1.0])  # one element missing
        sites.at[1, "vec"] = np.array([np.nan, np.nan])
        sites.at[1, "f"] = np.nan  # all responses missing
        se.utilities.add_sites_to_cache(sites, problem, db)

        assert se.utilities.drop_na_sites_from_cache(problem, db, how="all") == 1
        assert se.utilities.drop_na_sites_from_cache(problem, db, how="any") == 1
        assert _read_table(db)["x"].tolist() == [2.0]
