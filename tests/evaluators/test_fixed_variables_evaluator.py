"""Evaluator.__call__ handling of fixed variables (lower bound equals upper bound)."""

import numpy as np
import pandas as pd
import pytest

from standard_evaluator import (
    ArrayVariable,
    CategoricalVariable,
    FloatVariable,
    IntVariable,
    OptProblem,
)
from standard_evaluator.evaluators import Evaluator


class ArrayEvaluator(Evaluator):
    """y = x + sum(arr). Records how many sites were evaluated."""

    def __init__(self, **kwargs):
        self.evaluated = []
        super().__init__(**kwargs)

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        self.evaluated.append(len(sites))
        sites["y"] = [
            float(x) + float(np.sum(arr)) for x, arr in zip(sites["x"], sites["arr"])
        ]


def _array_problem(lower, upper, x_bounds=(-10.0, 10.0)) -> OptProblem:
    return OptProblem(
        name="fixed_array_problem",
        variables=[
            FloatVariable(name="x", bounds=x_bounds),
            ArrayVariable(
                name="arr",
                shape=(3,),
                bounds=(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)),
                default=np.asarray(lower, dtype=float),
            ),
        ],
        responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
        objectives=["y"],
        constraints=[],
    )


def _sites(x, arrays) -> pd.DataFrame:
    return pd.DataFrame({"x": x, "arr": [np.asarray(a, dtype=float) for a in arrays]})


class TestArrayVariables:
    def test_fully_fixed_array_variable(self):
        evaluator = ArrayEvaluator(
            opt_problem=_array_problem([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        )
        sites = _sites([1.0, 1.0], [[1.0, 2.0, 3.0], [1.0, 2.0, 9.0]])

        evaluator(sites)

        # The first row matches the fixed value, the second one does not
        assert sites["y"].iloc[0] == pytest.approx(7.0)
        assert np.isnan(sites["y"].iloc[1])
        assert evaluator.evaluated == [1]

    def test_fully_fixed_array_all_rows_valid(self):
        evaluator = ArrayEvaluator(
            opt_problem=_array_problem([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        )
        sites = _sites([1.0, 2.0], [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
        evaluator(sites)
        assert sites["y"].tolist() == pytest.approx([7.0, 8.0])
        assert evaluator.evaluated == [2]

    def test_partly_fixed_array_variable(self):
        # Element 0 is fixed to 1.0, elements 1 and 2 are free
        evaluator = ArrayEvaluator(
            opt_problem=_array_problem([1.0, 0.0, 0.0], [1.0, 5.0, 5.0])
        )
        sites = _sites(
            [0.0, 0.0, 0.0],
            [[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [1.0, 4.0, 4.0]],
        )

        evaluator(sites)

        assert sites["y"].iloc[0] == pytest.approx(6.0)
        assert np.isnan(sites["y"].iloc[1])
        assert sites["y"].iloc[2] == pytest.approx(9.0)
        assert evaluator.evaluated == [2]

    def test_array_without_fixed_entries_evaluates_all_rows(self):
        evaluator = ArrayEvaluator(
            opt_problem=_array_problem([0.0, 0.0, 0.0], [5.0, 5.0, 5.0])
        )
        sites = _sites([0.0, 0.0], [[1.0, 2.0, 3.0], [2.0, 2.0, 3.0]])
        evaluator(sites)
        assert sites["y"].tolist() == pytest.approx([6.0, 7.0])
        assert evaluator.evaluated == [2]

    def test_scalar_fixed_and_partly_fixed_array_together(self):
        evaluator = ArrayEvaluator(
            opt_problem=_array_problem(
                [1.0, 0.0, 0.0], [1.0, 5.0, 5.0], x_bounds=(2.0, 2.0)
            )
        )
        sites = _sites([2.0, 3.0, 2.0], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        evaluator(sites)
        assert sites["y"].iloc[0] == pytest.approx(3.0)
        assert np.isnan(sites["y"].iloc[1])
        assert np.isnan(sites["y"].iloc[2])
        assert evaluator.evaluated == [1]


class ScalarEvaluator(Evaluator):
    def __init__(self, **kwargs):
        self.evaluated = []
        super().__init__(**kwargs)

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        self.evaluated.append(len(sites))
        sites["y"] = sites["x"].to_numpy(dtype=float) * 2.0


def _scalar_problem(variable) -> OptProblem:
    return OptProblem(
        name="fixed_scalar_problem",
        variables=[variable],
        responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
        objectives=["y"],
        constraints=[],
    )


class TestScalarVariables:
    def test_fixed_float_variable(self):
        evaluator = ScalarEvaluator(
            opt_problem=_scalar_problem(FloatVariable(name="x", bounds=(2.0, 2.0)))
        )
        sites = pd.DataFrame({"x": [2.0, 3.0]})
        evaluator(sites)
        assert sites["y"].iloc[0] == 4.0
        assert np.isnan(sites["y"].iloc[1])
        assert evaluator.evaluated == [1]

    def test_fixed_int_variable(self):
        evaluator = ScalarEvaluator(
            opt_problem=_scalar_problem(IntVariable(name="x", bounds=(4, 4)))
        )
        sites = pd.DataFrame({"x": [4, 5]})
        evaluator(sites)
        assert sites["y"].iloc[0] == 8.0
        assert np.isnan(sites["y"].iloc[1])

    def test_tiny_range_is_not_fixed(self):
        # There is no tolerance: this variable has a real range
        evaluator = ScalarEvaluator(
            opt_problem=_scalar_problem(FloatVariable(name="x", bounds=(0.0, 1e-13)))
        )
        sites = pd.DataFrame({"x": [0.0, 1e-13]})
        evaluator(sites)
        assert sites["y"].notna().all()
        assert evaluator.evaluated == [2]

    def test_categorical_with_one_value_is_fixed(self):
        problem = OptProblem(
            name="single_category",
            variables=[
                FloatVariable(name="x", bounds=(-10.0, 10.0)),
                CategoricalVariable(name="mode", bounds=["only"]),
            ],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        evaluator = ScalarEvaluator(opt_problem=problem)
        sites = pd.DataFrame({"x": [1.0, 2.0], "mode": ["only", "only"]})
        evaluator(sites)
        assert sites["y"].tolist() == [2.0, 4.0]

    def test_categorical_with_several_values_is_free(self):
        problem = OptProblem(
            name="several_categories",
            variables=[
                FloatVariable(name="x", bounds=(-10.0, 10.0)),
                CategoricalVariable(name="mode", bounds=["a", "b", "c"]),
            ],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        evaluator = ScalarEvaluator(opt_problem=problem)
        sites = pd.DataFrame({"x": [1.0, 2.0], "mode": ["a", "c"]})
        evaluator(sites)
        assert sites["y"].tolist() == [2.0, 4.0]
        assert evaluator.evaluated == [2]


class ArrayResponseEvaluator(Evaluator):
    """y = 2 x, vec = [x, 3 x]. Only the responses in ``names`` are written."""

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        names = kwargs.get("names")
        x = sites["x"].to_numpy(dtype=float)
        if names is None or "y" in names:
            sites["y"] = 2.0 * x
        if names is None or "vec" in names:
            column = np.empty(len(sites), dtype=object)
            for position, value in enumerate(x):
                column[position] = np.array([value, 3.0 * value])
            sites["vec"] = column


def _array_response_problem() -> OptProblem:
    return OptProblem(
        name="array_response",
        variables=[FloatVariable(name="x", bounds=(2.0, 2.0)), IntVariable(name="n", bounds=(0, 5))],
        responses=[
            FloatVariable(name="y", bounds=(-np.inf, np.inf)),
            ArrayVariable(name="vec", shape=(2,), bounds=(-np.inf, np.inf)),
        ],
        objectives=["y"],
        constraints=[],
    )


class TestArrayResponsesWithFixedVariables:
    def test_invalid_row_gets_nan_array(self):
        evaluator = ArrayResponseEvaluator(opt_problem=_array_response_problem())
        sites = pd.DataFrame({"x": [2.0, 3.0, 2.0], "n": [1, 1, 2]})

        evaluator(sites)

        assert sites["y"].iloc[0] == 4.0
        assert np.isnan(sites["y"].iloc[1])
        np.testing.assert_array_equal(sites["vec"].iloc[0], [2.0, 6.0])
        assert sites["vec"].iloc[1].shape == (2,)
        assert np.isnan(sites["vec"].iloc[1]).all()
        np.testing.assert_array_equal(sites["vec"].iloc[2], [2.0, 6.0])

    def test_all_rows_valid(self):
        evaluator = ArrayResponseEvaluator(opt_problem=_array_response_problem())
        sites = pd.DataFrame({"x": [2.0, 2.0], "n": [1, 2]})
        evaluator(sites)
        assert sites["y"].tolist() == [4.0, 4.0]
        assert all(value.shape == (2,) for value in sites["vec"])

    def test_names_with_all_rows_valid(self):
        # Only the requested response is evaluated and returned
        evaluator = ArrayResponseEvaluator(opt_problem=_array_response_problem())
        sites = pd.DataFrame({"x": [2.0, 2.0], "n": [1, 2]})

        evaluator(sites, names=["y"])

        assert sites["y"].tolist() == [4.0, 4.0]
        assert "vec" not in sites.columns

    def test_names_for_array_response_with_an_invalid_row(self):
        evaluator = ArrayResponseEvaluator(opt_problem=_array_response_problem())
        sites = pd.DataFrame({"x": [2.0, 3.0], "n": [1, 1]})

        evaluator(sites, names=["vec"])

        np.testing.assert_array_equal(sites["vec"].iloc[0], [2.0, 6.0])
        assert np.isnan(sites["vec"].iloc[1]).all()
