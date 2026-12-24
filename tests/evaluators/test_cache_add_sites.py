"""Tests for evaluator.add_to_cache and cacher.add_sites."""

import numpy as np
import pandas as pd
import pytest

from standard_evaluator import (
    CategoricalVariable,
    FloatVariable,
    IntVariable,
    OptProblem,
)
from standard_evaluator.evaluators import Evaluator
from standard_evaluator.utilities import add_sites_to_cache

VARIABLES = ["x", "n", "mode"]
RESPONSES = ["f", "cnt", "label"]


class MixedEvaluator(Evaluator):
    """Evaluator with float, int and categorical inputs and outputs."""

    def __init__(self, **kwargs):
        self.evaluated = []
        super().__init__(**kwargs)

    def _evaluate(self, sites: pd.DataFrame, **kwargs) -> None:
        self.evaluated.append(len(sites))
        sites["f"] = sites["x"].to_numpy(dtype=float) + sites["n"].to_numpy(dtype=float)
        sites["cnt"] = sites["n"].to_numpy(dtype=int) * 2
        sites["label"] = np.where(sites["x"].to_numpy(dtype=float) > 0, "hi", "lo")


@pytest.fixture
def opt_problem() -> OptProblem:
    return OptProblem(
        name="add_sites_problem",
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
    # Responses differ from what MixedEvaluator computes, so a test can tell
    # if the stored response or a fresh evaluation was returned.
    return pd.DataFrame(
        {
            "x": [1.0, 2.0, -3.0],
            "n": [1, 2, 3],
            "mode": ["a", "b", "a"],
            "f": [100.0, 200.0, 300.0],
            "cnt": [11, 22, 33],
            "label": ["lo", "lo", "hi"],
        }
    )


@pytest.fixture
def db(tmp_path) -> str:
    return str(tmp_path / "add_sites.db")


class TestAvailability:
    def test_add_to_cache_only_with_cache(self, opt_problem, db):
        assert hasattr(MixedEvaluator(opt_problem=opt_problem, cache=db), "add_to_cache")
        assert not hasattr(MixedEvaluator(opt_problem=opt_problem), "add_to_cache")
        assert not hasattr(
            MixedEvaluator(opt_problem=opt_problem, logging=True), "add_to_cache"
        )


class TestAddToCache:
    def test_added_sites_are_not_evaluated(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        assert evaluator.add_to_cache(known_sites) == 3

        sites = known_sites[VARIABLES].copy()
        evaluator(sites)

        assert evaluator.evaluated == []
        assert sites["f"].tolist() == [100.0, 200.0, 300.0]
        assert sites["cnt"].tolist() == [11, 22, 33]
        assert sites["label"].astype(str).tolist() == ["lo", "lo", "hi"]

    def test_cache_content_after_add(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(known_sites)
        cache = evaluator.get_cache()
        assert len(cache) == 3
        assert cache["f"].tolist() == [100.0, 200.0, 300.0]
        assert list(cache.columns) == VARIABLES + RESPONSES

    def test_other_sites_are_still_evaluated(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(known_sites)

        sites = pd.DataFrame(
            {"x": [1.0, 5.0], "n": [1, 4], "mode": ["a", "a"]}
        )
        evaluator(sites)

        # The first site is cached, the second one is evaluated
        assert evaluator.evaluated == [1]
        assert sites["f"].tolist() == [100.0, 9.0]
        assert len(evaluator.get_cache()) == 4

    def test_added_sites_are_available_to_a_new_evaluator(
        self, opt_problem, known_sites, db
    ):
        MixedEvaluator(opt_problem=opt_problem, cache=db).add_to_cache(known_sites)

        second = MixedEvaluator(opt_problem=opt_problem, cache=db)
        assert len(second.get_cache()) == 3
        second(known_sites[VARIABLES].copy())
        assert second.evaluated == []

    def test_duplicate_of_evaluated_site_is_skipped(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator(known_sites[VARIABLES].copy())
        assert evaluator.evaluated == [3]

        # These sites have different responses but are duplicates
        assert evaluator.add_to_cache(known_sites) == 0
        cache = evaluator.get_cache()
        assert len(cache) == 3
        assert cache["f"].tolist() == [2.0, 4.0, 0.0]

    def test_second_add_adds_nothing(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        assert evaluator.add_to_cache(known_sites) == 3
        assert evaluator.add_to_cache(known_sites) == 0
        assert len(evaluator.get_cache()) == 3

    def test_nan_response_is_returned_and_not_evaluated(
        self, opt_problem, known_sites, db
    ):
        known_sites["f"] = [np.nan, 200.0, 300.0]
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        assert evaluator.add_to_cache(known_sites) == 3

        sites = known_sites[VARIABLES].copy()
        evaluator(sites)

        assert evaluator.evaluated == []
        assert np.isnan(sites.loc[0, "f"])
        assert sites.loc[1, "f"] == 200.0

    def test_failed_add_leaves_cache_unchanged(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(known_sites.iloc[:1])

        bad = known_sites.copy()
        bad.loc[2, "label"] = "unknown"
        with pytest.raises(ValueError):
            evaluator.add_to_cache(bad)
        assert len(evaluator.get_cache()) == 1

    def test_non_dataframe_raises_type_error(self, opt_problem, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        with pytest.raises(TypeError):
            evaluator.add_to_cache([1, 2, 3])

    def test_delta_option_is_used(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(
            opt_problem=opt_problem, cache=db, cache_options={"delta": 0.5}
        )
        close = known_sites.copy()
        close["x"] = [1.0, 1.2, 3.0]
        close["n"] = [1, 1, 1]
        close["mode"] = ["a", "a", "a"]
        # Second row is within 0.5 of the first one
        assert evaluator.add_to_cache(close) == 2


class TestAutoUpdate:
    def test_database_is_read_before_adding(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(
            opt_problem=opt_problem, cache=db, cache_options={"auto_update": True}
        )
        # Another process writes a site to the same database
        add_sites_to_cache(known_sites.iloc[:1], opt_problem, db)

        # The duplicate check must see the site that is only in the database
        assert evaluator.add_to_cache(known_sites) == 2
        assert len(evaluator.get_cache()) == 3

    def test_without_auto_update_database_is_not_read(
        self, opt_problem, known_sites, db
    ):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        add_sites_to_cache(known_sites.iloc[:1], opt_problem, db)
        # The in-memory cache does not know the site, so it is added again
        assert evaluator.add_to_cache(known_sites) == 3


class TestCacheWithLogging:
    def test_get_cache_and_add_to_cache_with_logger(
        self, opt_problem, known_sites, db
    ):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db, logging=True)

        assert hasattr(evaluator, "get_cache")
        assert hasattr(evaluator, "add_to_cache")
        assert hasattr(evaluator, "get_log")

        assert evaluator.add_to_cache(known_sites) == 3
        assert len(evaluator.get_cache()) == 3

        sites = known_sites[VARIABLES].copy()
        evaluator(sites)
        assert evaluator.evaluated == []
        assert sites["f"].tolist() == [100.0, 200.0, 300.0]

        # The logger sees the calls to the evaluator
        assert len(evaluator.get_log()) == 3


def _db_rows(db_name: str) -> pd.DataFrame:
    import sqlite3

    connection = sqlite3.connect(db_name)
    try:
        return pd.read_sql(
            "SELECT rowid AS rid, * FROM Design_Data ORDER BY rowid", connection
        )
    finally:
        connection.close()


class TestOverwrite:
    def test_overwrite_replaces_responses_that_the_evaluator_returns(
        self, opt_problem, known_sites, db
    ):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(known_sites)
        changed = known_sites.copy()
        changed["f"] = [1.0, 2.0, 3.0]

        assert evaluator.add_to_cache(changed, overwrite=True) == 3

        sites = known_sites[VARIABLES].copy()
        evaluator(sites)
        assert evaluator.evaluated == []
        assert sites["f"].tolist() == [1.0, 2.0, 3.0]
        assert evaluator.get_cache()["f"].tolist() == [1.0, 2.0, 3.0]
        assert _db_rows(db)["f"].tolist() == [1.0, 2.0, 3.0]

    def test_without_overwrite_cached_responses_stay(
        self, opt_problem, known_sites, db
    ):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(known_sites)
        changed = known_sites.copy()
        changed["f"] = [1.0, 2.0, 3.0]
        assert evaluator.add_to_cache(changed) == 0
        assert evaluator.get_cache()["f"].tolist() == [100.0, 200.0, 300.0]

    def test_overwrite_a_site_that_the_evaluator_computed(
        self, opt_problem, known_sites, db
    ):
        # The rows were written by evaluating, not by add_to_cache. Their rowids
        # must be known, so that the right database row is changed.
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator(known_sites[VARIABLES].iloc[:2].copy())
        evaluator(known_sites[VARIABLES].iloc[2:].copy())
        assert evaluator.evaluated == [2, 1]

        changed = known_sites.iloc[[1]].copy()
        changed["f"] = 555.0
        assert evaluator.add_to_cache(changed, overwrite=True) == 1

        rows = _db_rows(db)
        assert rows["rid"].tolist() == [1, 2, 3]
        assert rows["f"].tolist() == [2.0, 555.0, 0.0]
        assert evaluator.get_cache()["f"].tolist() == [2.0, 555.0, 0.0]

    def test_a_new_evaluator_reads_the_overwritten_responses(
        self, opt_problem, known_sites, db
    ):
        first = MixedEvaluator(opt_problem=opt_problem, cache=db)
        first.add_to_cache(known_sites)
        changed = known_sites.copy()
        changed["f"] = [1.0, 2.0, 3.0]
        first.add_to_cache(changed, overwrite=True)

        second = MixedEvaluator(opt_problem=opt_problem, cache=db)
        sites = known_sites[VARIABLES].copy()
        second(sites)
        assert second.evaluated == []
        assert sites["f"].tolist() == [1.0, 2.0, 3.0]

    def test_overwrite_with_auto_update_sees_rows_of_another_writer(
        self, opt_problem, known_sites, db
    ):
        evaluator = MixedEvaluator(
            opt_problem=opt_problem, cache=db, cache_options={"auto_update": True}
        )
        # Another process adds a site to the database
        add_sites_to_cache(known_sites.iloc[:1], opt_problem, db)

        changed = known_sites.iloc[:1].copy()
        changed["f"] = 42.0
        assert evaluator.add_to_cache(changed, overwrite=True) == 1
        assert _db_rows(db)["f"].tolist() == [42.0]
        assert len(evaluator.get_cache()) == 1

    def test_overwrite_the_same_site_twice(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(known_sites)
        for value in (1.0, 2.0):
            changed = known_sites.iloc[[0]].copy()
            changed["f"] = value
            evaluator.add_to_cache(changed, overwrite=True)
        assert evaluator.get_cache()["f"].tolist()[0] == 2.0
        assert _db_rows(db)["f"].tolist()[0] == 2.0


class TestDropNaFromCache:
    @staticmethod
    def _with_missing(known_sites: pd.DataFrame) -> pd.DataFrame:
        sites = known_sites.copy()
        sites["f"] = [np.nan, np.nan, 300.0]
        sites["cnt"] = pd.array([11, pd.NA, 33], dtype="Int64")
        sites["label"] = ["lo", None, "hi"]
        return sites

    def test_only_available_with_cache(self, opt_problem, db):
        assert hasattr(MixedEvaluator(opt_problem=opt_problem, cache=db), "drop_na_from_cache")
        assert not hasattr(MixedEvaluator(opt_problem=opt_problem), "drop_na_from_cache")

    def test_any_removes_sites_and_they_are_evaluated_again(
        self, opt_problem, known_sites, db
    ):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(self._with_missing(known_sites))

        assert evaluator.drop_na_from_cache() == 2

        assert len(evaluator.get_cache()) == 1
        assert len(_db_rows(db)) == 1
        sites = known_sites[VARIABLES].copy()
        evaluator(sites)
        # The two dropped sites are evaluated, the complete one is cached
        assert evaluator.evaluated == [2]
        assert sites.loc[2, "f"] == 300.0
        assert sites.loc[0, "f"] == 2.0
        assert sites.loc[1, "f"] == 4.0

    def test_all_only_removes_sites_without_any_response(
        self, opt_problem, known_sites, db
    ):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(self._with_missing(known_sites))
        assert evaluator.drop_na_from_cache(how="all") == 1
        assert len(evaluator.get_cache()) == 2

    def test_invalid_how_raises(self, opt_problem, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        with pytest.raises(ValueError, match="how"):
            evaluator.drop_na_from_cache(how="none")

    def test_nothing_to_drop(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        evaluator.add_to_cache(known_sites)
        assert evaluator.drop_na_from_cache() == 0
        assert len(evaluator.get_cache()) == 3

    def test_rowids_stay_correct_after_dropping(self, opt_problem, known_sites, db):
        # Dropping a row in the middle shifts the positions of the next rows.
        # Overwriting afterwards must change the right database row.
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        sites = known_sites.copy()
        sites["f"] = [100.0, np.nan, 300.0]
        evaluator.add_to_cache(sites)
        assert evaluator.drop_na_from_cache() == 1

        changed = known_sites.iloc[[2]].copy()
        changed["f"] = 999.0
        assert evaluator.add_to_cache(changed, overwrite=True) == 1

        rows = _db_rows(db)
        assert rows["rid"].tolist() == [1, 3]
        assert rows["f"].tolist() == [100.0, 999.0]
        assert evaluator.get_cache()["f"].tolist() == [100.0, 999.0]

    def test_new_rows_after_dropping_get_the_right_rowid(
        self, opt_problem, known_sites, db
    ):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db)
        sites = known_sites.copy()
        sites["f"] = [np.nan, 200.0, 300.0]
        evaluator.add_to_cache(sites)
        evaluator.drop_na_from_cache()
        evaluator(pd.DataFrame({"x": [8.0], "n": [4], "mode": ["a"]}))
        changed = pd.DataFrame(
            {"x": [8.0], "n": [4], "mode": ["a"], "f": [-1.0], "cnt": [1], "label": ["lo"]}
        )
        assert evaluator.add_to_cache(changed, overwrite=True) == 1
        assert _db_rows(db)["f"].tolist() == [200.0, 300.0, -1.0]

    def test_with_logger(self, opt_problem, known_sites, db):
        evaluator = MixedEvaluator(opt_problem=opt_problem, cache=db, logging=True)
        evaluator.add_to_cache(self._with_missing(known_sites))
        assert evaluator.drop_na_from_cache() == 2
        assert len(evaluator.get_cache()) == 1
