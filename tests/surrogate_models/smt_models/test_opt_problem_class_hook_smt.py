"""Tests for the OptProblem class hook of SMT-based surrogate models."""

import pytest

pytest.importorskip("smt")

from standard_evaluator.problem import OptProblem
from standard_evaluator.surrogate_models.smt_models import (
    LeastSquaresApproximationModel,
)


class _ExtraOptProblem(OptProblem):
    """An OptProblem subclass with one extra field."""

    note: str = "default"


class _ExtraFieldLSModel(LeastSquaresApproximationModel):
    """A least squares model whose OptProblem has an extra field."""

    @classmethod
    def _opt_problem_class(cls):
        return _ExtraOptProblem


def test_default_opt_problem_class_is_se_opt_problem():
    assert LeastSquaresApproximationModel._opt_problem_class() is OptProblem


def test_extra_opt_problem_field_survives_round_trip(opt_prob, sites):
    problem_data = opt_prob.model_dump()
    # The fixture renames the response but keeps the old objective name
    problem_data["objectives"] = [resp.name for resp in opt_prob.responses]
    extra_problem = _ExtraOptProblem.model_validate({**problem_data, "note": "kept"})
    model = _ExtraFieldLSModel(
        sites=sites,
        options=_ExtraFieldLSModel.required_options(),
        opt_problem=extra_problem,
    )
    model_dict = model.to_dict()
    assert model_dict["opt_problem"]["note"] == "kept"

    restored = _ExtraFieldLSModel.from_dict(model_dict)

    assert type(restored) is _ExtraFieldLSModel
    assert isinstance(restored.opt_problem, _ExtraOptProblem)
    assert restored.opt_problem.note == "kept"
