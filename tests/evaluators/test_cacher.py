"""Tests for the cacher decorator (names argument, categorical variables)."""

import numpy as np
import pandas as pd
import pytest

from standard_evaluator import (
    CategoricalVariable,
    FloatVariable,
    OptProblem,
)
from standard_evaluator.evaluators import Evaluator
from standard_evaluator.evaluators.decorators.cache import cacher
from standard_evaluator.surrogate_models.polynomial_model import (
    PolynomialModel,
    PolynomialModelOptions,
)

N_SITES = 12


@pytest.fixture
def surrogate_problem() -> OptProblem:
    return OptProblem(
        name="cache_surrogate_problem",
        variables=[
            FloatVariable(name="x0", bounds=(-5.0, 5.0)),
            FloatVariable(name="x1", bounds=(-5.0, 5.0)),
        ],
        responses=[
            FloatVariable(name="f", bounds=(-np.inf, np.inf)),
            FloatVariable(name="g", bounds=(-np.inf, np.inf)),
        ],
        objectives=["f"],
        constraints=[],
    )


@pytest.fixture
def surrogate_sites() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.uniform(-5.0, 5.0, size=(N_SITES, 2))
    return pd.DataFrame(
        {
            "x0": x[:, 0],
            "x1": x[:, 1],
            "f": x[:, 0] + 2.0 * x[:, 1],
            "g": x[:, 0] * x[:, 1],
        }
    )


def _make_model(problem, sites, **kwargs) -> PolynomialModel:
    return PolynomialModel(
        sites=sites.copy(),
        options=PolynomialModelOptions(degree=2),
        opt_problem=problem,
        **kwargs,
    )


def _count_eval_np_calls(model) -> list:
    """Wrap model.eval_np and return the list that records each call."""
    calls = []
    original = model.eval_np

    def counting_eval_np(*args, **kwargs):
        calls.append(len(args[0]))
        return original(*args, **kwargs)

    model.eval_np = counting_eval_np
    return calls


def _new_sites(n: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    x = rng.uniform(-4.0, 4.0, size=(n, 2))
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1]})


class TestCachedSurrogateModelNames:
    @pytest.mark.parametrize("names", [None, ["f"], ["g"], ["f", "g"]])
    def test_call_with_and_without_names(
        self, tmp_path, surrogate_problem, surrogate_sites, names
    ):
        plain = _make_model(surrogate_problem, surrogate_sites)
        cached = _make_model(
            surrogate_problem, surrogate_sites, cache=str(tmp_path / "cache.db")
        )
        calls = _count_eval_np_calls(cached)

        expected_sites = _new_sites()
        plain(expected_sites, names=names)

        result = _new_sites()
        cached(result, names=names)
        assert len(calls) == 1

        requested = names if names is not None else ["f", "g"]
        np.testing.assert_allclose(
            result[requested].to_numpy(dtype=float),
            expected_sites[requested].to_numpy(dtype=float),
        )

        # Second call with the same sites must be answered by the cache
        again = _new_sites()
        cached(again, names=names)
        assert len(calls) == 1
        np.testing.assert_allclose(
            again[requested].to_numpy(dtype=float),
            expected_sites[requested].to_numpy(dtype=float),
        )

    def test_cache_stores_all_responses_for_partial_names(
        self, tmp_path, surrogate_problem, surrogate_sites
    ):
        cached = _make_model(
            surrogate_problem, surrogate_sites, cache=str(tmp_path / "cache.db")
        )
        calls = _count_eval_np_calls(cached)

        cached(_new_sites(), names=["f"])
        cache_table = cached.get_cache()
        assert not cache_table[["f", "g"]].isna().any(axis=None)

        # Asking for the other response must not evaluate again
        cached(_new_sites(), names=["g"])
        assert len(calls) == 1

    def test_eval_list_with_names_uses_cache(
        self, tmp_path, surrogate_problem, surrogate_sites
    ):
        plain = _make_model(surrogate_problem, surrogate_sites)
        cached = _make_model(
            surrogate_problem, surrogate_sites, cache=str(tmp_path / "cache.db")
        )
        site_list = _new_sites().to_numpy().tolist()

        expected = plain.eval_list(site_list, names=["g"])
        result = cached.eval_list(site_list, names=["g"])
        np.testing.assert_allclose(result, expected)

        # Every site is now cached, so the cache table has all responses
        assert len(cached.get_cache()) == len(site_list)
        assert not cached.get_cache()[["f", "g"]].isna().any(axis=None)


class TestCacherKeywordArguments:
    @pytest.fixture
    def simple_cacher(self, tmp_path, surrogate_problem):
        received = []

        def func(sites, **kwargs):
            received.append(kwargs)
            sites["f"] = sites["x0"] + sites["x1"]
            sites["g"] = sites["x0"] - sites["x1"]

        wrapped = cacher(func, surrogate_problem, str(tmp_path / "simple.db"))
        return wrapped, received

    def test_names_is_not_passed_to_function(self, simple_cacher):
        wrapped, received = simple_cacher
        sites = pd.DataFrame({"x0": [1.0, 2.0], "x1": [3.0, 4.0]})
        wrapped(sites, names=["f"])
        assert received == [{}]
        assert sites["g"].tolist() == [-2.0, -2.0]

    def test_names_none_is_accepted(self, simple_cacher):
        wrapped, received = simple_cacher
        sites = pd.DataFrame({"x0": [1.0], "x1": [3.0]})
        wrapped(sites, names=None)
        assert received == [{}]

    def test_unknown_keyword_raises_type_error(self, simple_cacher):
        wrapped, received = simple_cacher
        sites = pd.DataFrame({"x0": [1.0], "x1": [3.0]})
        with pytest.raises(TypeError, match="std_deviations"):
            wrapped(sites, std_deviations=1.0)
        # Nothing was evaluated
        assert received == []

    def test_unknown_keyword_with_names_raises_type_error(self, simple_cacher):
        wrapped, _ = simple_cacher
        sites = pd.DataFrame({"x0": [1.0], "x1": [3.0]})
        with pytest.raises(TypeError, match="other"):
            wrapped(sites, names=["f"], other=1)


class CategoricalEvaluator(Evaluator):
    """Evaluator with a categorical variable that records evaluated sites."""

    def __init__(self, **kwargs):
        self.evaluated = []
        super().__init__(**kwargs)

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        self.evaluated.append(len(sites))
        offset = sites["mode"].astype(str).map({"a": 0.0, "b": 100.0}).to_numpy()
        sites["f"] = sites["x"].to_numpy(dtype=float) + offset


@pytest.fixture
def categorical_problem() -> OptProblem:
    return OptProblem(
        name="cache_categorical_problem",
        variables=[
            FloatVariable(name="x", bounds=(-10.0, 10.0)),
            CategoricalVariable(name="mode", bounds=["a", "b"]),
        ],
        responses=[FloatVariable(name="f", bounds=(-np.inf, np.inf))],
        objectives=["f"],
        constraints=[],
    )


class TestCategoricalVariableCache:
    def test_repeated_site_returns_cached_response(
        self, tmp_path, categorical_problem
    ):
        evaluator = CategoricalEvaluator(
            opt_problem=categorical_problem, cache=str(tmp_path / "cat.db")
        )
        first = pd.DataFrame({"x": [1.0, 2.0], "mode": ["a", "b"]})
        evaluator(first)
        assert evaluator.evaluated == [2]
        assert first["f"].tolist() == [1.0, 102.0]

        second = pd.DataFrame({"x": [2.0, 1.0], "mode": ["b", "a"]})
        evaluator(second)
        # Both sites were cached, so nothing was evaluated
        assert evaluator.evaluated == [2]
        assert second["f"].tolist() == [102.0, 1.0]

    def test_same_numeric_values_different_category_is_not_cached(
        self, tmp_path, categorical_problem
    ):
        evaluator = CategoricalEvaluator(
            opt_problem=categorical_problem, cache=str(tmp_path / "cat.db")
        )
        evaluator(pd.DataFrame({"x": [1.0], "mode": ["a"]}))

        other = pd.DataFrame({"x": [1.0], "mode": ["b"]})
        evaluator(other)

        assert evaluator.evaluated == [1, 1]
        assert other["f"].tolist() == [101.0]
