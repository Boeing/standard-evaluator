"""Tests for check_opt_prob."""

import subprocess
import sys

import numpy as np
import pytest

import standard_evaluator as se
from standard_evaluator import (
    ArrayVariable,
    CategoricalVariable,
    FloatVariable,
    IntVariable,
    OptProblem,
)
from standard_evaluator.utilities import check_opt_prob
from standard_evaluator.utilities.opt_problem_check import _split_element_name

INF = np.inf


def _set(problem: OptProblem, **fields) -> OptProblem:
    """Change fields without validation, to build a problem that breaks a rule."""
    for name, value in fields.items():
        object.__setattr__(problem, name, value)
    return problem


def _valid_problem(**overrides) -> OptProblem:
    arguments = dict(
        name="valid",
        variables=[
            FloatVariable(name="x", bounds=(-5.0, 5.0)),
            IntVariable(name="n", bounds=(0, 3)),
        ],
        responses=[
            FloatVariable(name="f", bounds=(-INF, INF)),
            FloatVariable(name="g", bounds=(-INF, 2.0)),
        ],
        objectives=["f"],
        constraints=["g"],
    )
    arguments.update(overrides)
    return OptProblem(**arguments)


class TestValidProblems:
    def test_valid_problem_passes(self):
        assert check_opt_prob(_valid_problem()) is None

    def test_exported_from_utilities(self):
        assert "check_opt_prob" in se.utilities.__all__

    def test_problem_without_constraints_passes(self):
        check_opt_prob(_valid_problem(constraints=[]))

    def test_objective_can_be_a_variable(self):
        check_opt_prob(_valid_problem(objectives=["x"]))

    def test_opt_problem_subclass_is_accepted(self):
        class MyProblem(OptProblem):
            note: str = "extra"

        check_opt_prob(
            MyProblem(
                name="sub",
                variables=[FloatVariable(name="x", bounds=(0.0, 1.0))],
                responses=[FloatVariable(name="f", bounds=(-INF, INF))],
                objectives=["f"],
                constraints=[],
            )
        )

    @pytest.mark.parametrize("bounds", [(0.0, INF), (-INF, 0.0), (-1.0, 1.0)])
    def test_constraint_needs_only_one_finite_bound(self, bounds):
        check_opt_prob(
            _valid_problem(
                responses=[
                    FloatVariable(name="f", bounds=(-INF, INF)),
                    FloatVariable(name="g", bounds=bounds),
                ]
            )
        )


class TestArgumentType:
    @pytest.mark.parametrize(
        "bad", [None, "problem", {"name": "x"}, 3, [], np.zeros(2)]
    )
    def test_wrong_type_raises_type_error(self, bad):
        with pytest.raises(TypeError, match="OptProblem"):
            check_opt_prob(bad)

    def test_evaluator_info_is_rejected(self):
        evaluator_info = se.EvaluatorInfo(
            name="info",
            inputs=[FloatVariable(name="x", bounds=(0.0, 1.0))],
            outputs=[FloatVariable(name="f", bounds=(-INF, INF))],
        )
        with pytest.raises(TypeError):
            check_opt_prob(evaluator_info)


class TestDunderNames:
    def test_variable_name_starting_with_double_underscore(self):
        problem = _valid_problem(
            variables=[FloatVariable(name="__x", bounds=(0.0, 1.0))],
            objectives=["f"],
            constraints=[],
        )
        with pytest.raises(ValueError, match="__x"):
            check_opt_prob(problem)

    def test_response_name_starting_with_double_underscore(self):
        problem = _valid_problem(
            responses=[FloatVariable(name="__f", bounds=(-INF, INF))],
            objectives=["__f"],
            constraints=[],
        )
        with pytest.raises(ValueError, match="__f"):
            check_opt_prob(problem)

    def test_single_underscore_is_allowed(self):
        check_opt_prob(
            _valid_problem(
                variables=[FloatVariable(name="_x", bounds=(0.0, 1.0))],
                constraints=[],
            )
        )


class TestObjectives:
    def test_no_objective_raises(self):
        with pytest.raises(ValueError, match="objective"):
            check_opt_prob(_valid_problem(objectives=[]))

    def test_undefined_objective_raises(self):
        problem = _set(_valid_problem(), objectives=["nope"])
        with pytest.raises(ValueError, match="nope"):
            check_opt_prob(problem)

    def test_array_element_objective_passes(self):
        problem = OptProblem(
            name="array_objective",
            variables=[FloatVariable(name="x", bounds=(0.0, 1.0))],
            responses=[ArrayVariable(name="E", shape=(2, 2), bounds=(-INF, INF))],
            objectives=["E[0,1]"],
            constraints=[],
        )
        check_opt_prob(problem)


class TestConstraints:
    def test_undefined_constraint_raises(self):
        problem = _set(_valid_problem(), constraints=["nope"])
        with pytest.raises(ValueError, match="nope"):
            check_opt_prob(problem)

    def test_constraint_on_a_variable_raises(self):
        problem = _set(_valid_problem(), constraints=["x"])
        with pytest.raises(ValueError, match="x"):
            check_opt_prob(problem)

    def test_constraint_without_finite_bound_raises(self):
        problem = _valid_problem(constraints=["f"])
        with pytest.raises(ValueError, match="no finite bound"):
            check_opt_prob(problem)

    def test_constraint_on_categorical_response_raises(self):
        problem = _valid_problem(
            responses=[
                FloatVariable(name="f", bounds=(-INF, INF)),
                CategoricalVariable(name="label", bounds=["lo", "hi"]),
            ],
            constraints=["label"],
        )
        with pytest.raises(ValueError, match="no finite bound"):
            check_opt_prob(problem)


class TestArrayResponses:
    @staticmethod
    def _array_problem(constraints, shape=(3,), lower=None, upper=None):
        lower = np.full(shape, -INF) if lower is None else lower
        upper = np.full(shape, INF) if upper is None else upper
        return OptProblem(
            name="array_constraints",
            variables=[FloatVariable(name="x", bounds=(0.0, 1.0))],
            responses=[
                FloatVariable(name="f", bounds=(-INF, INF)),
                ArrayVariable(name="ra", shape=shape, bounds=(lower, upper)),
            ],
            objectives=["f"],
            constraints=constraints,
        )

    def test_element_constraint_with_finite_bound_passes(self):
        upper = np.array([INF, 5.0, INF])
        check_opt_prob(self._array_problem(["ra[1]"], upper=upper))

    def test_bounded_sibling_does_not_rescue_unbounded_element(self):
        upper = np.array([INF, 5.0, INF])
        with pytest.raises(ValueError, match=r"ra\[0\]"):
            check_opt_prob(self._array_problem(["ra[0]"], upper=upper))

    def test_lower_bound_only_on_element(self):
        lower = np.array([-INF, -INF, 1.0])
        check_opt_prob(self._array_problem(["ra[2]"], lower=lower))

    def test_multi_dimensional_element_uses_comma_index(self):
        upper = np.full((2, 3), INF)
        upper[1, 2] = 7.0
        check_opt_prob(self._array_problem(["ra[1,2]"], shape=(2, 3), upper=upper))
        with pytest.raises(ValueError, match="no finite bound"):
            check_opt_prob(self._array_problem(["ra[0,1]"], shape=(2, 3), upper=upper))

    def test_all_elements_with_scalar_bound(self):
        problem = self._array_problem(
            ["ra[0]", "ra[1]", "ra[2]"],
            lower=np.full((3,), -1.0),
            upper=np.full((3,), 1.0),
        )
        check_opt_prob(problem)

    def test_index_out_of_range_raises(self):
        problem = _set(self._array_problem([]), constraints=["ra[7]"])
        with pytest.raises(ValueError, match="outside"):
            check_opt_prob(problem)

    def test_array_response_without_index_raises(self):
        problem = _set(self._array_problem([]), constraints=["ra"])
        with pytest.raises(ValueError, match="element"):
            check_opt_prob(problem)


class TestSplitElementName:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("r", ("r", None)),
            ("ra[0]", ("ra", (0,))),
            ("ra[1][2]", ("ra", (1, 2))),
            ("ra[1,2]", ("ra", (1, 2))),
            ("ra[1, 2]", ("ra", (1, 2))),
            ("G[0,0,1]", ("G", (0, 0, 1))),
        ],
    )
    def test_split(self, name, expected):
        assert _split_element_name(name) == expected

    def test_non_integer_index_raises(self):
        with pytest.raises(ValueError, match="integer"):
            _split_element_name("ra[x]")


class TestNoCircularImport:
    @pytest.mark.parametrize(
        "statement",
        [
            "import standard_evaluator.problem",
            "import standard_evaluator.utilities",
            "from standard_evaluator.utilities import check_opt_prob",
            "from standard_evaluator.utilities.opt_problem_check import check_opt_prob",
            "from standard_evaluator.problem import OptProblem",
        ],
    )
    def test_import_in_fresh_interpreter(self, statement):
        result = subprocess.run(
            [sys.executable, "-c", statement],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
