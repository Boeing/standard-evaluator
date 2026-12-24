"""Tests for CacheOptions, the options of the cache of an evaluator."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import standard_evaluator as se
from standard_evaluator import FloatVariable, OptProblem
from standard_evaluator.evaluators import CacheOptions, Evaluator
from standard_evaluator.evaluators.decorators.cache import cacher
from standard_evaluator.utilities import add_sites_to_cache


class CountingEvaluator(Evaluator):
    def __init__(self, **kwargs):
        self.evaluated = []
        super().__init__(**kwargs)

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        self.evaluated.append(len(sites))
        sites["f"] = sites["x"].to_numpy(dtype=float) * 2.0


@pytest.fixture
def problem() -> OptProblem:
    return OptProblem(
        name="options_problem",
        variables=[FloatVariable(name="x", bounds=(-10.0, 10.0))],
        responses=[FloatVariable(name="f", bounds=(-np.inf, np.inf))],
        objectives=["f"],
        constraints=[],
    )


class TestCacheOptions:
    def test_defaults(self):
        options = CacheOptions()
        assert options.table_name == "Design_Data"
        assert options.delta == 1e-8
        assert options.auto_update is False

    def test_exported(self):
        assert se.evaluators.CacheOptions is CacheOptions
        assert "CacheOptions" in se.evaluators.__all__
        assert "CacheOptions" in se.utilities.__all__
        assert se.utilities.CacheOptions is CacheOptions

    def test_values_are_stored(self):
        options = CacheOptions(table_name="my_table", delta=0.5, auto_update=True)
        assert options.model_dump() == {
            "table_name": "my_table",
            "delta": 0.5,
            "auto_update": True,
        }

    def test_integer_delta_is_accepted(self):
        assert CacheOptions(delta=1).delta == 1.0

    def test_unknown_option_is_rejected(self):
        with pytest.raises(ValidationError, match="auto_updat"):
            CacheOptions(auto_updat=True)

    @pytest.mark.parametrize("delta", [-1.0, -1e-12, float("nan"), float("inf")])
    def test_invalid_delta_is_rejected(self, delta):
        with pytest.raises(ValidationError):
            CacheOptions(delta=delta)

    def test_zero_delta_is_allowed(self):
        assert CacheOptions(delta=0.0).delta == 0.0

    @pytest.mark.parametrize(
        "name", ["", "1table", "my table", "a-b", "t; DROP TABLE x", 'quo"te']
    )
    def test_invalid_table_name_is_rejected(self, name):
        with pytest.raises(ValidationError):
            CacheOptions(table_name=name)

    def test_values_are_checked_when_they_are_changed(self):
        options = CacheOptions()
        with pytest.raises(ValidationError):
            options.delta = -1.0
        options.delta = 0.25
        assert options.delta == 0.25

    def test_validation_error_is_a_value_error(self):
        with pytest.raises(ValueError):
            CacheOptions(delta=-1.0)


class TestCoerce:
    def test_none_gives_the_defaults(self):
        assert CacheOptions.coerce(None) == CacheOptions()

    def test_instance_is_returned_as_it_is(self):
        options = CacheOptions(delta=0.1)
        assert CacheOptions.coerce(options) is options

    def test_dictionary_is_converted(self):
        assert CacheOptions.coerce({"delta": 0.1}) == CacheOptions(delta=0.1)

    def test_empty_dictionary_gives_the_defaults(self):
        assert CacheOptions.coerce({}) == CacheOptions()

    def test_dictionary_with_an_unknown_key_raises_value_error(self):
        with pytest.raises(ValueError):
            CacheOptions.coerce({"delta": 0.1, "typo": 1})

    @pytest.mark.parametrize("value", ["delta", 0.1, [("delta", 0.1)], 3])
    def test_other_types_raise_type_error(self, value):
        with pytest.raises(TypeError, match="cache_options"):
            CacheOptions.coerce(value)


class TestEvaluatorWithOptions:
    def test_instance_and_dictionary_give_the_same_cache(self, problem, tmp_path):
        close = pd.DataFrame({"x": [1.05]})
        for index, options in enumerate(
            [CacheOptions(delta=0.1), {"delta": 0.1}]
        ):
            evaluator = CountingEvaluator(
                opt_problem=problem,
                cache=str(tmp_path / f"cache{index}.db"),
                cache_options=options,
            )
            evaluator(pd.DataFrame({"x": [1.0]}))
            evaluator(close.copy())
            assert evaluator.evaluated == [1]

    def test_table_name_and_auto_update_from_an_instance(self, problem, tmp_path):
        db = str(tmp_path / "cache.db")
        options = CacheOptions(table_name="my_table", auto_update=True)
        evaluator = CountingEvaluator(opt_problem=problem, cache=db, cache_options=options)
        evaluator(pd.DataFrame({"x": [1.0]}))
        assert len(evaluator.get_cache()) == 1
        assert evaluator._evaluate._table_name == "my_table"
        assert evaluator._evaluate._auto_update is True

    def test_the_options_are_not_changed_by_the_evaluator(self, problem, tmp_path):
        options = CacheOptions(delta=0.3)
        CountingEvaluator(
            opt_problem=problem, cache=str(tmp_path / "cache.db"), cache_options=options
        )
        assert options == CacheOptions(delta=0.3)

    def test_invalid_dictionary_fails_when_the_evaluator_is_created(
        self, problem, tmp_path
    ):
        db = tmp_path / "cache.db"
        with pytest.raises(ValueError):
            CountingEvaluator(
                opt_problem=problem, cache=str(db), cache_options={"delta": -1}
            )
        assert not db.exists()

    def test_unknown_option_fails_when_the_evaluator_is_created(self, problem, tmp_path):
        with pytest.raises(ValueError, match="deltaa"):
            CountingEvaluator(
                opt_problem=problem,
                cache=str(tmp_path / "cache.db"),
                cache_options={"deltaa": 1},
            )

    def test_wrong_type_fails_when_the_evaluator_is_created(self, problem, tmp_path):
        with pytest.raises(TypeError, match="cache_options"):
            CountingEvaluator(
                opt_problem=problem,
                cache=str(tmp_path / "cache.db"),
                cache_options="delta=1",
            )

    def test_options_without_a_cache_are_ignored(self, problem):
        evaluator = CountingEvaluator(
            opt_problem=problem, cache_options=CacheOptions(delta=0.5)
        )
        assert not hasattr(evaluator, "get_cache")


class TestOtherEntryPoints:
    def test_cacher_checks_its_arguments(self, problem, tmp_path):
        db = str(tmp_path / "cache.db")
        with pytest.raises(ValueError):
            cacher(lambda sites: None, problem, db, delta=-1.0)
        with pytest.raises(ValueError):
            cacher(lambda sites: None, problem, db, table_name="not valid")

    def test_add_sites_to_cache_checks_delta(self, problem, tmp_path):
        sites = pd.DataFrame({"x": [1.0], "f": [2.0]})
        with pytest.raises(ValueError):
            add_sites_to_cache(sites, problem, str(tmp_path / "cache.db"), delta=-1.0)
