"""OptProblem maps and partials for partly fixed array variables."""

import numpy as np
import pandas as pd
import pytest

from standard_evaluator import (
    ArrayVariable,
    CategoricalVariable,
    FloatVariable,
    OptProblem,
    StringVariable,
)
from standard_evaluator.evaluators import Evaluator

WEIGHTS = np.array([1.0, 2.0, 3.0])


def _partly_fixed_problem() -> OptProblem:
    # arr[0] and arr[2] are fixed, arr[1] is free
    return OptProblem(
        name="partly_fixed",
        variables=[
            FloatVariable(name="x", bounds=(-10.0, 10.0)),
            ArrayVariable(
                name="arr",
                shape=(3,),
                bounds=(np.array([1.0, 0.0, 2.0]), np.array([1.0, 5.0, 2.0])),
            ),
        ],
        responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
        objectives=["y"],
        constraints=[],
    )


class WeightedEvaluator(Evaluator):
    """y = x + sum(WEIGHTS * arr)"""

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        sites["y"] = [
            float(x) + float(np.sum(WEIGHTS * np.asarray(arr, dtype=float)))
            for x, arr in zip(sites["x"], sites["arr"])
        ]


class TestVarMapForPartlyFixedArray:
    def test_fixed_column_is_per_element(self):
        problem = _partly_fixed_problem()
        assert problem.var_map["fixed"].tolist() == [False, True, False, True]

    def test_free_positions_leave_out_fixed_elements(self):
        problem = _partly_fixed_problem()
        assert problem.free_flat_var_positions.tolist() == [0, 2]
        assert problem.num_flat_vars == 2
        assert problem.full_to_free_var_index.tolist() == [0, -1, 1, -1]
        assert problem.free_flat_var_mask.tolist() == [True, False, True, False]

    def test_jac_and_grad_rows_are_compact_for_free_elements(self):
        var_map = _partly_fixed_problem().var_map
        assert var_map["jac_row"].tolist() == [0, None, 1, None]
        assert var_map["grad_row"].tolist() == [0, None, 1, None]

    def test_2d_array_uses_row_major_order(self):
        lower = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
        upper = np.array([[0.0, 2.0, 2.0], [4.0, 4.0, 9.0]])
        problem = OptProblem(
            name="two_d",
            variables=[ArrayVariable(name="m", shape=(2, 3), bounds=(lower, upper))],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        assert problem.var_map["fixed"].tolist() == [
            True, False, True, False, True, False
        ]
        assert problem.free_flat_var_positions.tolist() == [1, 3, 5]

    def test_fully_fixed_array_has_no_free_elements(self):
        values = np.array([1.0, 2.0])
        problem = OptProblem(
            name="fully_fixed",
            variables=[
                FloatVariable(name="x", bounds=(0.0, 1.0)),
                ArrayVariable(name="arr", shape=(2,), bounds=(values, values)),
            ],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        assert problem.var_map["fixed"].tolist() == [False, True, True]
        assert problem.num_flat_vars == 1

    def test_array_without_fixed_elements_is_all_free(self):
        problem = OptProblem(
            name="all_free",
            variables=[ArrayVariable(name="arr", shape=(3,), bounds=(-1.0, 1.0))],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        assert problem.var_map["fixed"].tolist() == [False, False, False]
        assert problem.num_flat_vars == 3


class TestOtherVariableTypes:
    def test_single_category_variable_is_fixed(self):
        problem = OptProblem(
            name="single_category",
            variables=[
                FloatVariable(name="x", bounds=(0.0, 1.0)),
                CategoricalVariable(name="mode", bounds=["only"]),
            ],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        assert problem.var_map["fixed"].tolist() == [False, True]

    def test_several_categories_are_not_fixed(self):
        problem = OptProblem(
            name="two_categories",
            variables=[CategoricalVariable(name="mode", bounds=["a", "b"])],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        assert problem.var_map["fixed"].tolist() == [False]

    def test_string_variable_stays_fixed_for_the_optimizer(self):
        problem = OptProblem(
            name="with_string",
            variables=[
                FloatVariable(name="x", bounds=(0.0, 1.0)),
                StringVariable(name="s"),
            ],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        assert problem.var_map["fixed"].tolist() == [False, True]

    def test_tiny_range_is_free(self):
        problem = OptProblem(
            name="tiny_range",
            variables=[FloatVariable(name="x", bounds=(0.0, 1e-13))],
            responses=[FloatVariable(name="y", bounds=(-np.inf, np.inf))],
            objectives=["y"],
            constraints=[],
        )
        assert problem.var_map["fixed"].tolist() == [False]


class TestGradientWithPartlyFixedArray:
    def test_gradient_has_one_column_per_free_element(self):
        problem = _partly_fixed_problem()
        evaluator = WeightedEvaluator(opt_problem=problem)
        sites = pd.DataFrame(
            {"x": [1.0, 2.0], "arr": [np.array([1.0, 2.0, 2.0]), np.array([1.0, 3.0, 2.0])]}
        )

        # The finite differences are called directly. evaluate_gradient caches
        # the partials with a hash of the sites, which does not work for array
        # valued columns.
        partials = evaluator._get_partials_by_central_difference(sites, problem)

        # Free elements are x (weight 1) and arr[1] (weight 2)
        assert partials.shape == (2, 1, 2)
        np.testing.assert_allclose(partials[:, 0, :], [[1.0, 2.0], [1.0, 2.0]], atol=1e-5)


class TestEvaluateGradientWithArrayColumns:
    """evaluate_gradient caches partials with a signature of the sites."""

    @staticmethod
    def _sites(second_value: float = 3.0) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "arr": [
                    np.array([1.0, 2.0, 2.0]),
                    np.array([1.0, second_value, 2.0]),
                ],
            }
        )

    def test_evaluate_gradient_with_array_variable(self):
        problem = _partly_fixed_problem()
        evaluator = WeightedEvaluator(opt_problem=problem)

        gradient = evaluator.evaluate_gradient(self._sites(), problem)

        assert gradient.shape == (2, 1, 2)
        np.testing.assert_allclose(gradient[:, 0, :], [[1.0, 2.0], [1.0, 2.0]], atol=1e-5)

    def test_evaluate_jacobian_with_array_variable(self):
        problem = _partly_fixed_problem()
        evaluator = WeightedEvaluator(opt_problem=problem)
        jacobian = evaluator.evaluate_jacobian(self._sites(), problem)
        # No constraints, so there are no rows
        assert jacobian.shape == (2, 0, 2)

    def test_same_sites_use_cached_partials(self):
        problem = _partly_fixed_problem()
        evaluator = WeightedEvaluator(opt_problem=problem)

        evaluator.evaluate_gradient(self._sites(), problem)
        evaluator.evaluate_gradient(self._sites(), problem)

        assert evaluator.num_finite_difference_evals == 1

    def test_changed_array_values_recompute_partials(self):
        problem = _partly_fixed_problem()
        evaluator = WeightedEvaluator(opt_problem=problem)

        evaluator.evaluate_gradient(self._sites(3.0), problem)
        evaluator.evaluate_gradient(self._sites(4.0), problem)

        assert evaluator.num_finite_difference_evals == 2

    def test_signature_changes_with_array_content(self):
        evaluator = WeightedEvaluator(opt_problem=_partly_fixed_problem())
        first = evaluator._compute_signature(self._sites(3.0))
        same = evaluator._compute_signature(self._sites(3.0))
        different = evaluator._compute_signature(self._sites(4.0))
        assert first == same
        assert first != different

    def test_scalar_only_sites_still_use_the_pandas_hash(self):
        evaluator = WeightedEvaluator(opt_problem=_partly_fixed_problem())
        sites = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        expected = pd.util.hash_pandas_object(sites, index=True).values.tobytes()
        assert evaluator._compute_signature(sites) == expected
