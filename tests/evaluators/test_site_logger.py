"""The site logger with array variables and array responses."""

import numpy as np
import pandas as pd
import pytest

from standard_evaluator import ArrayVariable, FloatVariable, OptProblem
from standard_evaluator.evaluators import Evaluator
from standard_evaluator.evaluators.decorators.site_logger import site_logger


class ArrayEvaluator(Evaluator):
    """y = x + sum(arr), vec = [x, sum(arr)]. Only the requested responses are written."""

    def __init__(self, **kwargs):
        self.evaluated = []
        super().__init__(**kwargs)

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        self.evaluated.append(len(sites))
        names = kwargs.get("names")
        x = sites["x"].to_numpy(dtype=float)
        totals = np.array([float(np.sum(arr)) for arr in sites["arr"]])
        if names is None or "y" in names:
            sites["y"] = x + totals
        if names is None or "vec" in names:
            column = np.empty(len(sites), dtype=object)
            for position, (xi, total) in enumerate(zip(x, totals)):
                column[position] = np.array([xi, total])
            sites["vec"] = column


def make_problem(arr_bounds=(-10.0, 10.0), x_bounds=(-10.0, 10.0)) -> OptProblem:
    return OptProblem(
        name="logger_arrays",
        variables=[
            FloatVariable(name="x", bounds=x_bounds),
            ArrayVariable(name="arr", shape=(2,), bounds=arr_bounds),
        ],
        responses=[
            FloatVariable(name="y", bounds=(-np.inf, np.inf)),
            ArrayVariable(name="vec", shape=(2,), bounds=(-np.inf, np.inf)),
        ],
        objectives=["y"],
        constraints=[],
    )


def inputs(*rows) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [row[0] for row in rows],
            "arr": [np.array(row[1], dtype=float) for row in rows],
        }
    )


@pytest.fixture
def evaluator() -> ArrayEvaluator:
    return ArrayEvaluator(opt_problem=make_problem(), logging=True)


class TestArraysInTheLog:
    def test_arrays_are_logged_in_cells(self, evaluator):
        evaluator(inputs((1.0, [2.0, 3.0]), (2.0, [0.0, 1.0])))

        log = evaluator.get_log()

        assert list(log.columns) == ["x", "arr", "y", "vec", "call_num"]
        assert len(log) == 2
        assert all(value.shape == (2,) for value in log["arr"])
        np.testing.assert_array_equal(log["arr"].iloc[0], [2.0, 3.0])
        np.testing.assert_array_equal(log["vec"].iloc[1], [2.0, 1.0])
        assert log["y"].tolist() == [6.0, 3.0]

    def test_calls_are_logged_in_order(self, evaluator):
        evaluator(inputs((1.0, [2.0, 3.0])))
        evaluator(inputs((5.0, [1.0, 1.0]), (6.0, [0.0, 0.0])))

        log = evaluator.get_log()

        assert log["call_num"].tolist() == [1, 2, 2]
        assert log["x"].tolist() == [1.0, 5.0, 6.0]
        np.testing.assert_array_equal(log["arr"].iloc[2], [0.0, 0.0])
        assert log.index.tolist() == [0, 1, 2]

    def test_changing_the_array_of_the_caller_does_not_change_the_log(self, evaluator):
        sites = inputs((1.0, [2.0, 3.0]))
        evaluator(sites)

        sites["arr"].iloc[0][0] = 99.0
        sites["vec"].iloc[0][1] = -1.0

        log = evaluator.get_log()
        np.testing.assert_array_equal(log["arr"].iloc[0], [2.0, 3.0])
        np.testing.assert_array_equal(log["vec"].iloc[0], [1.0, 5.0])

    def test_changing_the_returned_log_does_not_change_the_log(self, evaluator):
        evaluator(inputs((1.0, [2.0, 3.0])))

        first = evaluator.get_log()
        first["arr"].iloc[0][1] = -7.0
        first.loc[0, "x"] = 123.0

        again = evaluator.get_log()
        np.testing.assert_array_equal(again["arr"].iloc[0], [2.0, 3.0])
        assert again["x"].iloc[0] == 1.0

    def test_the_log_does_not_share_arrays_between_logged_sites(self, evaluator):
        shared = np.array([2.0, 3.0])
        sites = pd.DataFrame({"x": [1.0, 2.0], "arr": [shared, shared]})
        evaluator(sites)
        log = evaluator.get_log()
        log["arr"].iloc[0][0] = 50.0
        np.testing.assert_array_equal(evaluator.get_log()["arr"].iloc[1], [2.0, 3.0])

    def test_scalar_problems_are_not_changed(self):
        problem = OptProblem(
            name="scalar",
            variables=[FloatVariable(name="x", bounds=(-5.0, 5.0))],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )

        class Scalar(Evaluator):
            def _evaluate(self, sites, **kwargs):
                sites["y"] = sites["x"] * 2.0

        evaluator = Scalar(opt_problem=problem, logging=True)
        evaluator(pd.DataFrame({"x": [1.0, 2.0]}))
        evaluator(pd.DataFrame({"x": [3.0]}))
        log = evaluator.get_log()
        assert log["x"].tolist() == [1.0, 2.0, 3.0]
        assert log["y"].tolist() == [2.0, 4.0, 6.0]
        assert log["call_num"].tolist() == [1, 1, 2]


class TestUnrolledLog:
    def test_columns_for_each_element(self, evaluator):
        evaluator(inputs((1.0, [2.0, 3.0]), (2.0, [0.0, 1.0])))

        log = evaluator.get_log(unrolled=True)

        assert list(log.columns) == [
            "x", "arr[0]", "arr[1]", "y", "vec[0]", "vec[1]", "call_num",
        ]
        assert log["arr[1]"].tolist() == [3.0, 1.0]
        assert log["vec[0]"].tolist() == [1.0, 2.0]
        assert log["vec[1]"].tolist() == [5.0, 1.0]
        assert log["call_num"].tolist() == [1, 1]

    def test_multi_dimensional_arrays_use_row_major_names(self):
        problem = OptProblem(
            name="matrix",
            variables=[ArrayVariable(name="m", shape=(2, 2), bounds=(-5.0, 5.0))],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )

        class Matrix(Evaluator):
            def _evaluate(self, sites, **kwargs):
                sites["y"] = [float(np.sum(m)) for m in sites["m"]]

        evaluator = Matrix(opt_problem=problem, logging=True)
        evaluator(pd.DataFrame({"m": [np.array([[1.0, 2.0], [3.0, 4.0]])]}))
        log = evaluator.get_log(unrolled=True)
        assert list(log.columns)[:4] == ["m[0,0]", "m[0,1]", "m[1,0]", "m[1,1]"]
        assert log.loc[0, ["m[0,0]", "m[0,1]", "m[1,0]", "m[1,1]"]].tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_other_columns_keep_their_place(self, evaluator):
        sites = inputs((1.0, [2.0, 3.0]))
        sites["note"] = ["first"]
        evaluator(sites)
        log = evaluator.get_log(unrolled=True)
        assert list(log.columns) == [
            "x", "arr[0]", "arr[1]", "note", "y", "vec[0]", "vec[1]", "call_num",
        ]
        assert log["note"].tolist() == ["first"]

    def test_unrolled_log_has_only_numbers_and_can_be_saved(self, evaluator, tmp_path):
        evaluator(inputs((1.0, [2.0, 3.0]), (2.0, [0.0, 1.0])))
        log = evaluator.get_log(unrolled=True)

        path = tmp_path / "log.csv"
        log.to_csv(path, index=False)
        restored = pd.read_csv(path)

        pd.testing.assert_frame_equal(restored, log, check_dtype=False)

    def test_response_that_was_not_evaluated_gives_missing_values(self, evaluator):
        evaluator(inputs((1.0, [2.0, 3.0])), names=["y"])
        evaluator(inputs((2.0, [0.0, 1.0])))

        log = evaluator.get_log(unrolled=True)

        # The first call only evaluated y, so vec is missing there
        assert log["y"].tolist() == [6.0, 3.0]
        assert log["vec[0]"].isna().tolist() == [True, False]
        assert log["vec[1]"].isna().tolist() == [True, False]

    def test_unrolling_does_not_change_the_log(self, evaluator):
        evaluator(inputs((1.0, [2.0, 3.0])))
        evaluator.get_log(unrolled=True)
        assert list(evaluator.get_log().columns) == ["x", "arr", "y", "vec", "call_num"]

    def test_empty_log(self, evaluator):
        assert len(evaluator.get_log()) == 0
        assert len(evaluator.get_log(unrolled=True)) == 0

    def test_unrolled_without_a_problem_raises(self):
        logger = site_logger(lambda sites, **kwargs: None)
        with pytest.raises(ValueError, match="opt_problem"):
            logger.get_log(unrolled=True)

    def test_array_of_the_wrong_size_raises(self):
        problem = make_problem()
        logger = site_logger(lambda sites, **kwargs: None, opt_problem=problem)
        logger(inputs((1.0, [2.0, 3.0, 4.0])))
        with pytest.raises(ValueError, match="arr"):
            logger.get_log(unrolled=True)


class TestWithOtherFeatures:
    def test_with_cache(self, tmp_path):
        evaluator = ArrayEvaluator(
            opt_problem=make_problem(),
            logging=True,
            cache=str(tmp_path / "cache.db"),
        )
        evaluator(inputs((1.0, [2.0, 3.0])))
        evaluator(inputs((1.0, [2.0, 3.0]), (4.0, [1.0, 1.0])))

        # The second call has one cached and one new site, and both are logged
        assert evaluator.evaluated == [1, 1]
        log = evaluator.get_log()
        assert log["call_num"].tolist() == [1, 2, 2]
        assert log["y"].tolist() == [6.0, 6.0, 6.0]
        np.testing.assert_array_equal(log["vec"].iloc[1], [1.0, 5.0])
        np.testing.assert_array_equal(log["arr"].iloc[2], [1.0, 1.0])

    def test_with_fixed_array_elements(self):
        lower = np.array([-10.0, 2.0])
        upper = np.array([10.0, 2.0])
        problem = make_problem(arr_bounds=(lower, upper))
        evaluator = ArrayEvaluator(opt_problem=problem, logging=True)

        # The second site does not have the fixed value. It is not evaluated, so
        # the caller gets NaN responses for it and it is not logged
        sites = inputs((1.0, [5.0, 2.0]), (1.0, [5.0, 3.0]))
        evaluator(sites)

        assert evaluator.evaluated == [1]
        assert np.isnan(sites["vec"].iloc[1]).all()
        log = evaluator.get_log()
        assert len(log) == 1
        assert log["y"].iloc[0] == 8.0
        np.testing.assert_array_equal(log["arr"].iloc[0], [5.0, 2.0])
        unrolled = evaluator.get_log(unrolled=True)
        assert unrolled["arr[1]"].tolist() == [2.0]

    def test_with_a_surrogate_model(self):
        from standard_evaluator.surrogate_models.polynomial_model import (
            PolynomialModel,
            PolynomialModelOptions,
        )

        problem = make_problem()
        rng = np.random.default_rng(0)
        rows = []
        for _ in range(20):
            x = rng.uniform(-5, 5)
            arr = rng.uniform(-5, 5, 2)
            rows.append(
                {
                    "x": x,
                    "arr": arr,
                    "y": x + arr.sum(),
                    "vec": np.array([x, arr.sum()]),
                }
            )
        model = PolynomialModel(
            sites=pd.DataFrame(rows),
            options=PolynomialModelOptions(degree=1),
            opt_problem=problem,
            logging=True,
        )

        model(inputs((1.0, [2.0, 3.0])))

        log = model.get_log()
        assert len(log) == 1
        np.testing.assert_allclose(log["vec"].iloc[0], [1.0, 5.0], atol=1e-8)
        assert model.get_log(unrolled=True).loc[0, "arr[1]"] == 3.0
