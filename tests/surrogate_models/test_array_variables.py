"""Surrogate models with array variables as inputs and as responses."""

import numpy as np
import pandas as pd
import pytest

from standard_evaluator import ArrayVariable, FloatVariable, OptProblem
from standard_evaluator.surrogate_models.polynomial_model import (
    PolynomialModel,
    PolynomialModelOptions,
)

N_SITES = 30


def _truth(x, arr):
    """Responses y (scalar) and vec (array of 2)."""
    y = x + 2.0 * arr[0] - arr[1]
    vec = np.array([x + arr[0], arr[1] - 2.0 * x])
    return y, vec


def make_problem(lower=(-5.0, -5.0), upper=(5.0, 5.0)) -> OptProblem:
    return OptProblem(
        name="array_model_problem",
        variables=[
            FloatVariable(name="x", bounds=(-5.0, 5.0)),
            ArrayVariable(
                name="arr",
                shape=(2,),
                bounds=(np.array(lower, dtype=float), np.array(upper, dtype=float)),
            ),
        ],
        responses=[
            FloatVariable(name="y", bounds=(-np.inf, np.inf)),
            ArrayVariable(name="vec", shape=(2,), bounds=(-np.inf, np.inf)),
        ],
        objectives=["y"],
        constraints=[],
    )


def make_sites(problem: OptProblem, n: int = N_SITES, seed: int = 0) -> pd.DataFrame:
    """Sites with arrays in the cells. Fixed elements get their fixed value."""
    rng = np.random.default_rng(seed)
    arr_var = problem.variables[1]
    lower, upper = np.asarray(arr_var.bounds[0]), np.asarray(arr_var.bounds[1])
    rows = []
    for _ in range(n):
        x = rng.uniform(-5.0, 5.0)
        arr = np.where(lower == upper, lower, rng.uniform(-5.0, 5.0, size=2))
        y, vec = _truth(x, arr)
        rows.append({"x": x, "arr": arr, "y": y, "vec": vec})
    return pd.DataFrame(rows)


def make_model(problem=None, sites=None, **kwargs) -> PolynomialModel:
    problem = make_problem() if problem is None else problem
    sites = make_sites(problem) if sites is None else sites
    return PolynomialModel(
        sites=sites,
        options=PolynomialModelOptions(degree=1),
        opt_problem=problem,
        **kwargs,
    )


def new_inputs(problem: OptProblem, n: int = 4, seed: int = 5) -> pd.DataFrame:
    return make_sites(problem, n=n, seed=seed)[["x", "arr"]]


def expected(inputs: pd.DataFrame):
    y = [_truth(x, a)[0] for x, a in zip(inputs["x"], inputs["arr"])]
    vec = [_truth(x, a)[1] for x, a in zip(inputs["x"], inputs["arr"])]
    return np.array(y), np.vstack(vec)


class TestStructure:
    def test_model_can_be_built(self):
        model = make_model()
        assert isinstance(model, PolynomialModel)

    def test_flat_names_and_counts(self):
        model = make_model()
        assert model.flat_inputs == ["x", "arr[0]", "arr[1]"]
        assert model.flat_outputs == ["y", "vec[0]", "vec[1]"]
        assert model.nonconstant_variables == ["x", "arr[0]", "arr[1]"]
        assert model.nind == 3
        assert model.ndep == 3
        # The public names stay the names of the variables and responses
        assert model.inputs == ["x", "arr"]
        assert model.outputs == ["y", "vec"]

    def test_sites_keep_arrays_in_cells(self):
        model = make_model()
        assert list(model.sites.columns) == ["x", "arr", "y", "vec"]
        assert model.nsites == N_SITES
        assert model.sites["arr"].iloc[0].shape == (2,)
        assert model.sites_input.shape == (N_SITES, 3)
        assert model.sites_output.shape == (N_SITES, 3)
        assert model.xlb.shape == (3,)
        assert model.xub.shape == (3,)

    def test_sites_with_a_column_for_each_element(self):
        problem = make_problem()
        rolled = make_sites(problem)
        flat = pd.DataFrame(
            {
                "x": rolled["x"],
                "arr[0]": [a[0] for a in rolled["arr"]],
                "arr[1]": [a[1] for a in rolled["arr"]],
                "y": rolled["y"],
                "vec[0]": [v[0] for v in rolled["vec"]],
                "vec[1]": [v[1] for v in rolled["vec"]],
            }
        )
        model = make_model(problem, flat)
        reference = make_model(problem, rolled)
        np.testing.assert_allclose(model.sites_input, reference.sites_input)
        np.testing.assert_allclose(model.sites_output, reference.sites_output)
        assert model.sites["arr"].iloc[0].shape == (2,)


class TestIndices:
    def test_all_responses(self):
        assert make_model().get_response_indices() == [0, 1, 2]

    def test_array_response_has_an_index_for_each_element(self):
        assert make_model().get_response_indices(["vec"]) == [1, 2]

    def test_order_of_names_is_kept(self):
        assert make_model().get_response_indices(["vec", "y"]) == [1, 2, 0]

    def test_single_element_name(self):
        assert make_model().get_response_indices(["vec[1]"]) == [2]

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError):
            make_model().get_response_indices(["nope"])


class TestEvaluation:
    def test_call_fills_scalar_and_array_responses(self):
        problem = make_problem()
        model = make_model(problem)
        inputs = new_inputs(problem)

        model(inputs)

        y_expected, vec_expected = expected(inputs)
        np.testing.assert_allclose(inputs["y"].to_numpy(dtype=float), y_expected, atol=1e-8)
        np.testing.assert_allclose(np.vstack(inputs["vec"]), vec_expected, atol=1e-8)
        assert all(value.shape == (2,) for value in inputs["vec"])

    def test_call_with_names_only_fills_named_responses(self):
        problem = make_problem()
        model = make_model(problem)
        inputs = new_inputs(problem)

        model(inputs, names=["vec"])

        assert "vec" in inputs.columns
        assert "y" not in inputs.columns
        _, vec_expected = expected(inputs)
        np.testing.assert_allclose(np.vstack(inputs["vec"]), vec_expected, atol=1e-8)

    def test_call_with_scalar_name_only(self):
        problem = make_problem()
        model = make_model(problem)
        inputs = new_inputs(problem)
        model(inputs, names=["y"])
        assert "vec" not in inputs.columns
        y_expected, _ = expected(inputs)
        np.testing.assert_allclose(inputs["y"].to_numpy(dtype=float), y_expected, atol=1e-8)

    def test_eval_np_uses_flat_columns(self):
        problem = make_problem()
        model = make_model(problem)
        inputs = new_inputs(problem)
        flat = np.array([[x, a[0], a[1]] for x, a in zip(inputs["x"], inputs["arr"])])

        result = model.eval_np(flat)

        y_expected, vec_expected = expected(inputs)
        assert result.shape == (4, 3)
        np.testing.assert_allclose(result[:, 0], y_expected, atol=1e-8)
        np.testing.assert_allclose(result[:, 1:], vec_expected, atol=1e-8)

    def test_eval_np_with_names(self):
        problem = make_problem()
        model = make_model(problem)
        flat = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]])
        result = model.eval_np(flat, names=["vec"])
        assert result.shape == (2, 2)
        np.testing.assert_allclose(result[0], _truth(1.0, np.array([2.0, 3.0]))[1], atol=1e-8)

    def test_eval_list_with_unrolled_sites(self):
        problem = make_problem()
        model = make_model(problem)
        result = model.eval_list([[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]], names=["y"])
        np.testing.assert_allclose(
            result,
            [[_truth(1.0, np.array([2.0, 3.0]))[0]], [_truth(0.5, np.array([-1.0, 4.0]))[0]]],
            atol=1e-8,
        )

    def test_jacobian_has_one_row_per_input_element(self):
        problem = make_problem()
        model = make_model(problem)
        jac = model.jacobian(np.array([[1.0, 2.0, 3.0]]))
        # The layout is (npts, ndep, nind). The first output is y = x + 2 a0 - a1
        assert jac.shape == (1, 3, 3)
        np.testing.assert_allclose(jac[0, 0, :], [1.0, 2.0, -1.0], atol=1e-8)
        # vec[1] = a1 - 2 x
        np.testing.assert_allclose(jac[0, 2, :], [-2.0, 0.0, 1.0], atol=1e-8)


class TestFixedArrayElements:
    @staticmethod
    def _partly_fixed():
        # arr[1] is fixed to 1.0
        return make_problem(lower=(-5.0, 1.0), upper=(5.0, 1.0))

    def test_fixed_element_is_constant(self):
        model = make_model(self._partly_fixed())
        assert model.flat_inputs == ["x", "arr[0]", "arr[1]"]
        assert model.nonconstant_variables == ["x", "arr[0]"]
        assert model.nind == 2
        # The array variable is only partly fixed
        assert model.constant_variables == {}

    def test_model_fits_and_predicts_with_fixed_element(self):
        problem = self._partly_fixed()
        model = make_model(problem)
        inputs = new_inputs(problem)
        model(inputs)
        y_expected, vec_expected = expected(inputs)
        np.testing.assert_allclose(inputs["y"].to_numpy(dtype=float), y_expected, atol=1e-8)
        np.testing.assert_allclose(np.vstack(inputs["vec"]), vec_expected, atol=1e-8)

    def test_site_with_wrong_fixed_value_gets_nan(self):
        problem = self._partly_fixed()
        model = make_model(problem)
        inputs = pd.DataFrame(
            {"x": [1.0, 1.0], "arr": [np.array([2.0, 1.0]), np.array([2.0, 3.0])]}
        )
        model(inputs)
        assert not np.isnan(inputs["y"].iloc[0])
        assert np.isnan(inputs["y"].iloc[1])

    def test_training_sites_must_have_the_fixed_value(self):
        problem = self._partly_fixed()
        sites = make_sites(problem)
        sites.at[3, "arr"] = np.array([0.5, 2.0])
        with pytest.raises(ValueError, match="fixed value"):
            make_model(problem, sites)

    def test_to_dict_round_trip_with_fixed_element(self):
        problem = self._partly_fixed()
        model = make_model(problem)
        restored = PolynomialModel.from_dict(model.to_dict())
        flat = np.array([[1.0, 2.0], [0.5, -1.0]])
        np.testing.assert_allclose(restored.eval_np(flat), model.eval_np(flat))
        assert restored.nonconstant_variables == ["x", "arr[0]"]

    def test_fully_fixed_array_is_a_constant_variable(self):
        problem = make_problem(lower=(1.0, 2.0), upper=(1.0, 2.0))
        model = make_model(problem)
        assert model.nonconstant_variables == ["x"]
        assert model.nind == 1
        assert list(model.constant_variables) == [1]
        name, value = model.constant_variables[1]
        assert name == "arr"
        np.testing.assert_array_equal(value, [1.0, 2.0])
        inputs = pd.DataFrame({"x": [1.0, 2.0], "arr": [np.array([1.0, 2.0])] * 2})
        model(inputs)
        np.testing.assert_allclose(
            inputs["y"].to_numpy(dtype=float),
            [_truth(1.0, np.array([1.0, 2.0]))[0], _truth(2.0, np.array([1.0, 2.0]))[0]],
            atol=1e-8,
        )


class TestSerialization:
    def test_to_dict_and_from_dict(self):
        problem = make_problem()
        model = make_model(problem)

        restored = PolynomialModel.from_dict(model.to_dict())

        assert type(restored) is PolynomialModel
        assert restored.flat_outputs == model.flat_outputs
        inputs = new_inputs(problem)
        again = inputs.copy()
        model(inputs)
        restored(again)
        np.testing.assert_allclose(np.vstack(again["vec"]), np.vstack(inputs["vec"]))
        assert restored.sites["arr"].iloc[0].shape == (2,)
        assert restored.nsites == model.nsites

    def test_dictionary_survives_json_numpy(self):
        import json_numpy

        problem = make_problem()
        model = make_model(problem)
        text = json_numpy.dumps(model.to_dict())
        restored = PolynomialModel.from_dict(json_numpy.loads(text))
        flat = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(restored.eval_np(flat), model.eval_np(flat))


class TestUpdate:
    """Uses a model that stores the new sites. PolynomialModel does not update."""

    @staticmethod
    def _model(problem, sites):
        pytest.importorskip("smt")
        from standard_evaluator.surrogate_models.smt_models import (
            LeastSquaresApproximationModel,
        )

        return LeastSquaresApproximationModel(
            sites=sites,
            options=LeastSquaresApproximationModel.required_options(),
            opt_problem=problem,
        )

    def test_update_with_dataframe(self):
        problem = make_problem()
        model = self._model(problem, make_sites(problem, n=20, seed=1))
        extra = make_sites(problem, n=5, seed=2)

        model.update(extra)

        assert model.nsites == 25
        assert model.sites["arr"].iloc[-1].shape == (2,)
        assert model.sites_input.shape == (25, 3)

    def test_update_with_dataframe_without_arrays_in_cells(self):
        problem = make_problem()
        model = self._model(problem, make_sites(problem, n=20, seed=1))
        extra = make_sites(problem, n=5, seed=2)
        flat = pd.DataFrame(
            {
                "x": extra["x"],
                "arr[0]": [a[0] for a in extra["arr"]],
                "arr[1]": [a[1] for a in extra["arr"]],
                "y": extra["y"],
                "vec[0]": [v[0] for v in extra["vec"]],
                "vec[1]": [v[1] for v in extra["vec"]],
            }
        )

        model.update(flat)

        assert model.nsites == 25

    def test_update_with_numpy_array(self):
        problem = make_problem()
        model = self._model(problem, make_sites(problem, n=20, seed=1))
        extra = make_sites(problem, n=3, seed=3)
        flat = np.array(
            [
                [x, a[0], a[1], y, v[0], v[1]]
                for x, a, y, v in zip(extra["x"], extra["arr"], extra["y"], extra["vec"])
            ]
        )

        model.update(flat)

        assert model.nsites == 23
        assert model.sites["vec"].iloc[-1].shape == (2,)

    def test_update_with_wrong_number_of_columns_raises(self):
        problem = make_problem()
        model = self._model(problem, make_sites(problem, n=20, seed=1))
        with pytest.raises(ValueError, match="wrong number of columns"):
            model.update(np.zeros((2, 5)))

    def test_update_with_fixed_element_keeps_constants(self):
        problem = make_problem(lower=(-5.0, 1.0), upper=(5.0, 1.0))
        model = self._model(problem, make_sites(problem, n=20, seed=1))
        extra = make_sites(problem, n=3, seed=3)
        flat = np.array(
            [
                [x, a[0], y, v[0], v[1]]
                for x, a, y, v in zip(extra["x"], extra["arr"], extra["y"], extra["vec"])
            ]
        )

        model.update(flat)

        assert model.nsites == 23
        # The fixed element is added back to the stored sites
        assert all(value[1] == 1.0 for value in model.sites["arr"])

    def test_duplicates_are_removed(self):
        problem = make_problem()
        sites = make_sites(problem)
        duplicated = pd.concat([sites, sites.iloc[:3]], ignore_index=True)
        model = make_model(problem, duplicated)
        assert model.nsites == N_SITES

    def test_same_inputs_with_different_responses_raise(self):
        problem = make_problem()
        sites = make_sites(problem)
        clash = sites.iloc[[0]].copy()
        clash["y"] = clash["y"] + 1.0
        with pytest.raises(ValueError, match="different responses"):
            make_model(problem, pd.concat([sites, clash], ignore_index=True))


class TestResponseModels:
    def test_restrict_to_array_response(self):
        problem = make_problem()
        model = make_model(problem)

        restricted = model.get_response_models(["vec"])

        assert restricted.outputs == ["vec"]
        assert restricted.flat_outputs == ["vec[0]", "vec[1]"]
        assert restricted.ndep == 2
        flat = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]])
        np.testing.assert_allclose(
            restricted.eval_np(flat), model.eval_np(flat, names=["vec"]), atol=1e-8
        )

    def test_restrict_to_scalar_response(self):
        model = make_model()
        restricted = model.get_response_models(["y"])
        assert restricted.ndep == 1
        flat = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(
            restricted.eval_np(flat), model.eval_np(flat, names=["y"]), atol=1e-8
        )

    def test_order_of_target_names_does_not_change_the_result(self):
        model = make_model()
        flat = np.array([[1.0, 2.0, 3.0]])
        first = model.get_response_models(["y", "vec"]).eval_np(flat)
        second = model.get_response_models(["vec", "y"]).eval_np(flat)
        np.testing.assert_allclose(first, second)
        np.testing.assert_allclose(first, model.eval_np(flat))


class TestCache:
    """A surrogate model with array variables and a cache."""

    @staticmethod
    def _count_eval_np_calls(model) -> list:
        calls = []
        original = model.eval_np

        def counting_eval_np(*args, **kwargs):
            calls.append(len(args[0]))
            return original(*args, **kwargs)

        model.eval_np = counting_eval_np
        return calls

    def test_second_call_uses_the_cache(self, tmp_path):
        problem = make_problem()
        plain = make_model(problem)
        cached = make_model(problem, cache=str(tmp_path / "cache.db"))
        calls = self._count_eval_np_calls(cached)

        first = new_inputs(problem)
        cached(first)
        assert calls == [4]

        second = new_inputs(problem)
        cached(second)
        assert calls == [4]

        reference = new_inputs(problem)
        plain(reference)
        np.testing.assert_allclose(
            second["y"].to_numpy(dtype=float), reference["y"].to_numpy(dtype=float)
        )
        np.testing.assert_allclose(np.vstack(second["vec"]), np.vstack(reference["vec"]))
        assert all(value.shape == (2,) for value in second["vec"])

    def test_names_with_cache(self, tmp_path):
        problem = make_problem()
        cached = make_model(problem, cache=str(tmp_path / "cache.db"))
        inputs = new_inputs(problem)
        cached(inputs, names=["vec"])
        _, vec_expected = expected(inputs)
        np.testing.assert_allclose(np.vstack(inputs["vec"]), vec_expected, atol=1e-8)
        # The cache stores all responses, unrolled
        cache = cached.get_cache()
        assert list(cache.columns) == [
            "x", "arr[0]", "arr[1]", "y", "vec[0]", "vec[1]",
        ]
        assert not cache.isna().any(axis=None)

    def test_add_to_cache_with_arrays(self, tmp_path):
        problem = make_problem()
        cached = make_model(problem, cache=str(tmp_path / "cache.db"))
        calls = self._count_eval_np_calls(cached)
        known = make_sites(problem, n=3, seed=11)
        assert cached.add_to_cache(known) == 3

        sites = known[["x", "arr"]].copy()
        cached(sites)
        assert calls == []
        np.testing.assert_allclose(sites["y"].to_numpy(dtype=float), known["y"].to_numpy(dtype=float))


smt = pytest.importorskip("smt")


class TestSmtModel:
    @staticmethod
    def _model(problem=None, sites=None):
        from standard_evaluator.surrogate_models.smt_models import (
            LeastSquaresApproximationModel,
        )

        problem = make_problem() if problem is None else problem
        sites = make_sites(problem) if sites is None else sites
        return LeastSquaresApproximationModel(
            sites=sites,
            options=LeastSquaresApproximationModel.required_options(),
            opt_problem=problem,
        )

    def test_predicts_array_and_scalar_responses(self):
        problem = make_problem()
        model = self._model(problem)
        assert model.nind == 3
        assert model.ndep == 3
        inputs = new_inputs(problem)

        model(inputs)

        y_expected, vec_expected = expected(inputs)
        np.testing.assert_allclose(inputs["y"].to_numpy(dtype=float), y_expected, atol=1e-6)
        np.testing.assert_allclose(np.vstack(inputs["vec"]), vec_expected, atol=1e-6)

    def test_names_select_array_response(self):
        problem = make_problem()
        model = self._model(problem)
        flat = np.array([[1.0, 2.0, 3.0]])
        result = model.eval_np(flat, names=["vec"])
        assert result.shape == (1, 2)
        np.testing.assert_allclose(result[0], _truth(1.0, np.array([2.0, 3.0]))[1], atol=1e-6)

    def test_partly_fixed_array(self):
        problem = make_problem(lower=(-5.0, 1.0), upper=(5.0, 1.0))
        model = self._model(problem)
        assert model.nonconstant_variables == ["x", "arr[0]"]
        inputs = new_inputs(problem)
        model(inputs)
        y_expected, _ = expected(inputs)
        np.testing.assert_allclose(inputs["y"].to_numpy(dtype=float), y_expected, atol=1e-6)

    def test_to_dict_round_trip_with_fixed_element(self):
        from standard_evaluator.surrogate_models.smt_models import (
            LeastSquaresApproximationModel,
        )

        problem = make_problem(lower=(-5.0, 1.0), upper=(5.0, 1.0))
        model = self._model(problem)

        restored = LeastSquaresApproximationModel.from_dict(model.to_dict())

        flat = np.array([[1.0, 2.0], [0.5, -1.0]])
        np.testing.assert_allclose(restored.eval_np(flat), model.eval_np(flat), atol=1e-8)
        assert restored.nsites == model.nsites

    def test_xlimits_have_a_row_for_each_free_element(self):
        from standard_evaluator.surrogate_models.smt_models.abstract_smt_model import (
            AbstractSmtModelOptions,
            _options_to_smt_dict,
        )

        problem = make_problem(lower=(-4.0, 1.0), upper=(3.0, 1.0))
        options = AbstractSmtModelOptions(use_xlimits=True)
        result = _options_to_smt_dict(
            options, opt_problem=problem, nonconstant_variables=["x", "arr[0]"]
        )
        np.testing.assert_array_equal(result["xlimits"], [[-5.0, 5.0], [-4.0, 3.0]])
        result_all = _options_to_smt_dict(options, opt_problem=problem)
        np.testing.assert_array_equal(
            result_all["xlimits"], [[-5.0, 5.0], [-4.0, 3.0], [1.0, 1.0]]
        )
