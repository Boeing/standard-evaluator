"""The cache with array variables and array responses."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

from standard_evaluator import ArrayVariable, FloatVariable, OptProblem
from standard_evaluator.evaluators import Evaluator
from standard_evaluator.utilities import add_sites_to_cache

FLAT_COLUMNS = ["x", "arr[0]", "arr[1]", "y", "vec[0]", "vec[1]"]


class ArrayEvaluator(Evaluator):
    """y = x + sum(arr), vec = [x, sum(arr)]. Records the evaluated sites."""

    def __init__(self, **kwargs):
        self.evaluated = []
        super().__init__(**kwargs)

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        self.evaluated.append(len(sites))
        x = sites["x"].to_numpy(dtype=float)
        totals = np.array([float(np.sum(arr)) for arr in sites["arr"]])
        sites["y"] = x + totals
        column = np.empty(len(sites), dtype=object)
        for position, (xi, total) in enumerate(zip(x, totals)):
            column[position] = np.array([xi, total])
        sites["vec"] = column


@pytest.fixture
def problem() -> OptProblem:
    return OptProblem(
        name="cache_arrays",
        variables=[
            FloatVariable(name="x", bounds=(-10.0, 10.0)),
            ArrayVariable(name="arr", shape=(2,), bounds=(-10.0, 10.0)),
        ],
        responses=[
            FloatVariable(name="y", bounds=(-np.inf, np.inf)),
            ArrayVariable(name="vec", shape=(2,), bounds=(-np.inf, np.inf)),
        ],
        objectives=["y"],
        constraints=[],
    )


@pytest.fixture
def db(tmp_path) -> str:
    return str(tmp_path / "arrays.db")


def _inputs(*rows) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [row[0] for row in rows],
            "arr": [np.array(row[1], dtype=float) for row in rows],
        }
    )


def _table(db_name: str) -> pd.DataFrame:
    connection = sqlite3.connect(db_name)
    try:
        return pd.read_sql("SELECT * FROM Design_Data", connection)
    finally:
        connection.close()


class TestEvaluationWithCache:
    def test_second_call_is_answered_by_the_cache(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        first = _inputs((1.0, [2.0, 3.0]), (2.0, [0.0, 1.0]))
        evaluator(first)
        assert evaluator.evaluated == [2]

        second = _inputs((1.0, [2.0, 3.0]), (2.0, [0.0, 1.0]))
        evaluator(second)

        assert evaluator.evaluated == [2]
        assert second["y"].tolist() == first["y"].tolist() == [6.0, 3.0]
        np.testing.assert_array_equal(second["vec"].iloc[0], [1.0, 5.0])
        np.testing.assert_array_equal(second["vec"].iloc[1], [2.0, 1.0])
        assert all(value.shape == (2,) for value in second["vec"])

    def test_cache_and_database_are_unrolled(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        evaluator(_inputs((1.0, [2.0, 3.0])))

        cache = evaluator.get_cache()
        assert list(cache.columns) == FLAT_COLUMNS
        assert cache.loc[0, "arr[1]"] == 3.0
        assert cache.loc[0, "vec[1]"] == 5.0
        assert list(_table(db).columns) == FLAT_COLUMNS

    def test_a_new_evaluator_reads_the_database(self, problem, db):
        ArrayEvaluator(opt_problem=problem, cache=db)(_inputs((1.0, [2.0, 3.0])))

        second = ArrayEvaluator(opt_problem=problem, cache=db)
        sites = _inputs((1.0, [2.0, 3.0]))
        second(sites)

        assert second.evaluated == []
        assert sites["y"].iloc[0] == 6.0
        np.testing.assert_array_equal(sites["vec"].iloc[0], [1.0, 5.0])

    def test_cached_and_new_sites_keep_their_order(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        evaluator(_inputs((1.0, [2.0, 3.0])))

        sites = _inputs((5.0, [1.0, 1.0]), (1.0, [2.0, 3.0]), (7.0, [0.0, 0.0]))
        evaluator(sites)

        assert evaluator.evaluated == [1, 2]
        assert sites["y"].tolist() == [7.0, 6.0, 7.0]
        np.testing.assert_array_equal(sites["vec"].iloc[0], [5.0, 2.0])
        np.testing.assert_array_equal(sites["vec"].iloc[1], [1.0, 5.0])
        np.testing.assert_array_equal(sites["vec"].iloc[2], [7.0, 0.0])

    def test_one_different_array_element_is_a_different_site(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        evaluator(_inputs((1.0, [2.0, 3.0])))
        sites = _inputs((1.0, [2.0, 3.5]))
        evaluator(sites)
        assert evaluator.evaluated == [1, 1]
        assert sites["y"].iloc[0] == 6.5

    def test_array_values_within_delta_are_the_same_site(self, problem, db):
        evaluator = ArrayEvaluator(
            opt_problem=problem, cache=db, cache_options={"delta": 0.1}
        )
        evaluator(_inputs((1.0, [2.0, 3.0])))
        sites = _inputs((1.0, [2.0, 3.05]))
        evaluator(sites)
        assert evaluator.evaluated == [1]
        assert sites["y"].iloc[0] == 6.0

    def test_with_logger(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db, logging=True)
        sites = _inputs((1.0, [2.0, 3.0]))
        evaluator(sites)
        evaluator(_inputs((1.0, [2.0, 3.0])))
        assert evaluator.evaluated == [1]
        assert len(evaluator.get_log()) == 2


class TestAddToCacheWithArrays:
    @staticmethod
    def _known() -> pd.DataFrame:
        sites = _inputs((1.0, [2.0, 3.0]), (2.0, [0.0, 1.0]))
        sites["y"] = [100.0, 200.0]
        sites["vec"] = [np.array([1.0, 1.0]), np.array([2.0, 2.0])]
        return sites

    def test_added_sites_are_not_evaluated(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        assert evaluator.add_to_cache(self._known()) == 2

        sites = _inputs((1.0, [2.0, 3.0]), (2.0, [0.0, 1.0]))
        evaluator(sites)

        assert evaluator.evaluated == []
        assert sites["y"].tolist() == [100.0, 200.0]
        np.testing.assert_array_equal(sites["vec"].iloc[1], [2.0, 2.0])

    def test_unrolled_sites_are_accepted(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        flat = pd.DataFrame(
            {
                "x": [1.0],
                "arr[0]": [2.0],
                "arr[1]": [3.0],
                "y": [100.0],
                "vec[0]": [1.0],
                "vec[1]": [1.0],
            }
        )
        assert evaluator.add_to_cache(flat) == 1
        sites = _inputs((1.0, [2.0, 3.0]))
        evaluator(sites)
        assert evaluator.evaluated == []

    def test_array_with_wrong_size_raises(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        bad = self._known()
        bad.at[0, "arr"] = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="arr"):
            evaluator.add_to_cache(bad)
        assert len(evaluator.get_cache()) == 0

    def test_overwrite(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        evaluator.add_to_cache(self._known())
        changed = self._known().iloc[[0]].copy()
        changed["y"] = 5.0
        changed.at[0, "vec"] = np.array([9.0, 8.0])

        assert evaluator.add_to_cache(changed, overwrite=True) == 1

        sites = _inputs((1.0, [2.0, 3.0]))
        evaluator(sites)
        assert evaluator.evaluated == []
        assert sites["y"].iloc[0] == 5.0
        np.testing.assert_array_equal(sites["vec"].iloc[0], [9.0, 8.0])
        assert _table(db).loc[0, ["vec[0]", "vec[1]"]].tolist() == [9.0, 8.0]

    def test_nan_array_response_is_returned_and_not_evaluated(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        known = self._known().iloc[[0]].copy()
        known.at[0, "vec"] = np.array([np.nan, np.nan])
        evaluator.add_to_cache(known)

        sites = _inputs((1.0, [2.0, 3.0]))
        evaluator(sites)

        assert evaluator.evaluated == []
        assert np.isnan(sites["vec"].iloc[0]).all()
        assert sites["vec"].iloc[0].shape == (2,)

    def test_drop_na_with_array_responses(self, problem, db):
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        known = self._known()
        known.at[0, "vec"] = np.array([np.nan, 1.0])
        evaluator.add_to_cache(known)

        assert evaluator.drop_na_from_cache(how="all") == 0
        assert evaluator.drop_na_from_cache(how="any") == 1

        sites = _inputs((1.0, [2.0, 3.0]), (2.0, [0.0, 1.0]))
        evaluator(sites)
        # Only the dropped site is evaluated again
        assert evaluator.evaluated == [1]
        assert sites["y"].tolist() == [6.0, 200.0]

    def test_function_and_evaluator_use_the_same_table(self, problem, db):
        add_sites_to_cache(self._known(), problem, db)
        evaluator = ArrayEvaluator(opt_problem=problem, cache=db)
        sites = _inputs((1.0, [2.0, 3.0]))
        evaluator(sites)
        assert evaluator.evaluated == []
        assert sites["y"].iloc[0] == 100.0
