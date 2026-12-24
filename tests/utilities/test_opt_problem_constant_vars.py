"""Tests for get_opt_problem_constant_vars, which uses the fixed variable rule."""

import numpy as np
import pytest

from standard_evaluator import (
    ArrayVariable,
    CategoricalVariable,
    FloatVariable,
    IntVariable,
    OptProblem,
    StringVariable,
)
from standard_evaluator.utilities import get_opt_problem_constant_vars


def _problem(*variables) -> OptProblem:
    return OptProblem(
        name="constant_vars_problem",
        variables=list(variables),
        responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
        objectives=["y"],
        constraints=[],
    )


def test_no_constant_variables():
    problem = _problem(
        FloatVariable(name="a", bounds=(0.0, 1.0)),
        IntVariable(name="b", bounds=(0, 5)),
    )
    assert get_opt_problem_constant_vars(problem) == {}


def test_float_int_and_categorical_constants_use_variable_index():
    problem = _problem(
        FloatVariable(name="free", bounds=(0.0, 1.0)),
        FloatVariable(name="f", bounds=(2.5, 2.5)),
        IntVariable(name="i", bounds=(7, 7)),
        CategoricalVariable(name="c", bounds=["only"]),
        CategoricalVariable(name="c2", bounds=["a", "b"]),
    )
    assert get_opt_problem_constant_vars(problem) == {
        1: ("f", 2.5),
        2: ("i", 7),
        3: ("c", "only"),
    }


def test_no_tolerance_for_small_ranges():
    problem = _problem(
        FloatVariable(name="tiny", bounds=(0.0, 1e-13)),
        FloatVariable(name="tiny_units", bounds=(1.0, 1.0 + 1e-14)),
    )
    assert get_opt_problem_constant_vars(problem) == {}


def test_string_variable_is_not_constant():
    problem = _problem(
        FloatVariable(name="a", bounds=(1.0, 1.0)),
        StringVariable(name="s"),
    )
    assert get_opt_problem_constant_vars(problem) == {0: ("a", 1.0)}


def test_array_without_fixed_entries_does_not_raise():
    # The old rule used abs(ub - lb) <= 1e-12, which fails for array bounds
    problem = _problem(
        FloatVariable(name="a", bounds=(0.0, 1.0)),
        ArrayVariable(name="arr", shape=(3,), bounds=(-1.0, 1.0)),
    )
    assert get_opt_problem_constant_vars(problem) == {}


def test_partly_fixed_array_is_not_constant():
    lower = np.array([1.0, 0.0, 2.0])
    upper = np.array([1.0, 5.0, 2.0])
    problem = _problem(ArrayVariable(name="arr", shape=(3,), bounds=(lower, upper)))
    assert get_opt_problem_constant_vars(problem) == {}


def test_fully_fixed_array_is_constant():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    problem = _problem(
        FloatVariable(name="a", bounds=(0.0, 1.0)),
        ArrayVariable(name="arr", shape=(2, 2), bounds=(values, values)),
    )
    constants = get_opt_problem_constant_vars(problem)
    assert list(constants) == [1]
    name, value = constants[1]
    assert name == "arr"
    np.testing.assert_array_equal(value, values)


@pytest.mark.parametrize("bounds", [(np.nan, np.nan), (np.inf, np.inf)])
def test_nan_and_infinite_equal_bounds_are_not_constant(bounds):
    problem = _problem(FloatVariable(name="a", bounds=bounds))
    assert get_opt_problem_constant_vars(problem) == {}
