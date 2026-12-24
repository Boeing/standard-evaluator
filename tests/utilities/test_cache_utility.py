"""Tests for add_sites_to_cache and the shared cache helpers."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

import standard_evaluator as se
from standard_evaluator import (
    ArrayVariable,
    CategoricalVariable,
    FloatVariable,
    IntVariable,
    OptProblem,
)
from standard_evaluator.utilities import add_sites_to_cache
from standard_evaluator.utilities.cache_utility import (
    _find_new_sites,
    _get_cache_dtypes,
    _prepare_sites,
)

TABLE = "Design_Data"


@pytest.fixture
def opt_problem() -> OptProblem:
    return OptProblem(
        name="cache_utility_problem",
        variables=[
            FloatVariable(name="x", bounds=(-10.0, 10.0)),
            IntVariable(name="n", bounds=(0, 10)),
            CategoricalVariable(name="mode", bounds=["a", "b"]),
        ],
        responses=[
            FloatVariable(name="f", bounds=(-np.inf, np.inf)),
            IntVariable(name="cnt", bounds=(-1000, 1000)),
            CategoricalVariable(name="label", bounds=["lo", "hi"]),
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
        added = add_sites_to_cache(known_sites, opt_problem, db)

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
        assert add_sites_to_cache(known_sites, opt_problem, db) == 3
        assert add_sites_to_cache(known_sites, opt_problem, db) == 0
        assert len(_read_table(db)) == 3

    def test_custom_table_name(self, opt_problem, known_sites, db):
        add_sites_to_cache(known_sites, opt_problem, db, table_name="my_table")
        assert _table_names(db) == ["my_table"]

    def test_appends_to_existing_table(self, opt_problem, known_sites, db):
        add_sites_to_cache(known_sites.iloc[:2], opt_problem, db)
        added = add_sites_to_cache(known_sites, opt_problem, db)
        assert added == 1
        assert len(_read_table(db)) == 3

    def test_extra_columns_are_ignored_and_input_is_unchanged(
        self, opt_problem, known_sites, db
    ):
        sites = known_sites.copy()
        sites["misc"] = ["p", "q", "r"]
        before = sites.copy(deep=True)

        add_sites_to_cache(sites, opt_problem, db)

        assert "misc" not in _read_table(db).columns
        pd.testing.assert_frame_equal(sites, before)

    def test_nonzero_index_is_accepted(self, opt_problem, known_sites, db):
        sites = known_sites.copy()
        sites.index = [10, 20, 30]
        assert add_sites_to_cache(sites, opt_problem, db) == 3


class TestValidation:
    @pytest.mark.parametrize("bad", [None, [1, 2], {"x": [1.0]}, np.zeros((2, 6))])
    def test_non_dataframe_raises_type_error(self, opt_problem, db, bad):
        with pytest.raises(TypeError, match="DataFrame"):
            add_sites_to_cache(bad, opt_problem, db)

    @pytest.mark.parametrize("column", ["x", "n", "mode", "f", "cnt", "label"])
    def test_missing_column_raises_value_error(
        self, opt_problem, known_sites, db, column
    ):
        with pytest.raises(ValueError, match=column):
            add_sites_to_cache(known_sites.drop(columns=[column]), opt_problem, db)

    def test_non_integer_in_int_variable(self, opt_problem, known_sites, db):
        known_sites["n"] = [1.0, 2.5, 3.0]
        with pytest.raises(ValueError, match="non-integer"):
            add_sites_to_cache(known_sites, opt_problem, db)

    def test_non_integer_in_int_response(self, opt_problem, known_sites, db):
        known_sites["cnt"] = [2.0, 4.1, 6.0]
        with pytest.raises(ValueError, match="non-integer"):
            add_sites_to_cache(known_sites, opt_problem, db)

    def test_whole_floats_in_int_column_are_accepted(
        self, opt_problem, known_sites, db
    ):
        known_sites["n"] = [1.0, 2.0, 3.0]
        assert add_sites_to_cache(known_sites, opt_problem, db) == 3

    def test_unknown_category_in_variable(self, opt_problem, known_sites, db):
        known_sites["mode"] = ["a", "zzz", "a"]
        with pytest.raises(ValueError, match="zzz"):
            add_sites_to_cache(known_sites, opt_problem, db)

    def test_unknown_category_in_response(self, opt_problem, known_sites, db):
        known_sites["label"] = ["hi", "medium", "lo"]
        with pytest.raises(ValueError, match="medium"):
            add_sites_to_cache(known_sites, opt_problem, db)

    def test_non_numeric_in_float_column(self, opt_problem, known_sites, db):
        known_sites["x"] = ["1.0", "abc", "3.0"]
        with pytest.raises(ValueError, match="'x'"):
            add_sites_to_cache(known_sites, opt_problem, db)

    @pytest.mark.parametrize("column", ["x", "n", "mode"])
    def test_variable_nan_raises_value_error(
        self, opt_problem, known_sites, db, column
    ):
        known_sites[column] = known_sites[column].astype(object)
        known_sites.loc[1, column] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            add_sites_to_cache(known_sites, opt_problem, db)

    def test_invalid_table_name(self, opt_problem, known_sites, db):
        with pytest.raises(ValueError, match="table name"):
            add_sites_to_cache(
                known_sites, opt_problem, db, table_name="t; DROP TABLE x"
            )

    @pytest.mark.parametrize("where", ["variable", "response"])
    def test_array_type_raises_value_error(self, db, where):
        array = ArrayVariable(name="a", shape=(2,), bounds=(-np.inf, np.inf))
        scalar_var = FloatVariable(name="x", bounds=(-1.0, 1.0))
        scalar_resp = FloatVariable(name="f", bounds=(-np.inf, np.inf))
        if where == "variable":
            variables, responses = [scalar_var, array], [scalar_resp]
        else:
            variables, responses = [scalar_var], [scalar_resp, array]
        problem = OptProblem(
            name="array_problem",
            variables=variables,
            responses=responses,
            objectives=["f"],
            constraints=[],
        )
        sites = pd.DataFrame({"x": [0.0], "f": [1.0], "a": [np.zeros(2)]})
        with pytest.raises(ValueError, match="class_type"):
            add_sites_to_cache(sites, problem, db)

    def test_existing_table_with_different_columns(self, opt_problem, known_sites, db):
        connection = sqlite3.connect(db)
        connection.execute(f"CREATE TABLE {TABLE} (a REAL, b REAL)")
        connection.commit()
        connection.close()

        with pytest.raises(ValueError, match="columns"):
            add_sites_to_cache(known_sites, opt_problem, db)
        assert len(_read_table(db)) == 0

    def test_failed_check_writes_nothing(self, opt_problem, known_sites, db):
        # First two rows are valid, the last row has an unknown category
        known_sites.loc[2, "label"] = "bad"
        with pytest.raises(ValueError):
            add_sites_to_cache(known_sites, opt_problem, db)
        # No table is created and so no rows are written
        assert _table_names(db) == []

    def test_failed_check_leaves_existing_rows(self, opt_problem, known_sites, db):
        add_sites_to_cache(known_sites.iloc[:1], opt_problem, db)
        bad = known_sites.copy()
        bad["n"] = [1.0, 2.0, 2.5]
        with pytest.raises(ValueError):
            add_sites_to_cache(bad, opt_problem, db)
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
        assert add_sites_to_cache(sites, opt_problem, db) == 2
        table = _read_table(db)
        assert table["f"].tolist() == [10.0, 20.0]

    def test_duplicate_of_cached_site_is_skipped(self, opt_problem, known_sites, db):
        add_sites_to_cache(known_sites, opt_problem, db)
        again = known_sites.iloc[[0]].copy()
        again["x"] = again["x"] + 1e-10
        again["f"] = 123.0
        assert add_sites_to_cache(again, opt_problem, db) == 0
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
        assert add_sites_to_cache(sites, opt_problem, db) == 2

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
        assert add_sites_to_cache(sites, opt_problem, db) == 2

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
        assert add_sites_to_cache(sites, opt_problem, db, delta=0.5) == 2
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
        assert add_sites_to_cache(sites, opt_problem, db, delta=0.4) == 2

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
        assert add_sites_to_cache(sites, opt_problem, db, delta=0.4) == 1


class TestNanResponses:
    def test_nan_responses_are_written(self, opt_problem, known_sites, db):
        known_sites["f"] = [np.nan, 4.0, 0.0]
        known_sites["cnt"] = pd.array([2, pd.NA, 6], dtype="Int64")
        known_sites["label"] = ["hi", "hi", None]

        assert add_sites_to_cache(known_sites, opt_problem, db) == 3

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
