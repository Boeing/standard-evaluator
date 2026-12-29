"""A variable without ``class_type`` is a float variable, not a categorical one."""

import pytest
from pydantic import TypeAdapter

from standard_evaluator.problem import (
    ArrayVariable,
    CategoricalVariable,
    FloatVariable,
    IntVariable,
    OptProblem,
    StringVariable,
    Variable,
)


def test_missing_class_type_is_float() -> None:
    """A variable and a response with only name and bounds are float variables."""
    op = OptProblem(
        variables=[{"name": "x0", "bounds": [-2.0, 2.0]}],
        responses=[{"name": "f", "bounds": [0.0, 5000.0]}],
    )
    assert type(op.variables[0]) is FloatVariable
    assert type(op.responses[0]) is FloatVariable
    assert op.variables[0].class_type == "float"


def test_explicit_class_types_are_respected() -> None:
    """Each explicit ``class_type`` selects the matching variable class."""
    op = OptProblem(
        variables=[
            {"name": "a", "class_type": "int", "bounds": [0, 5]},
            {"name": "b", "class_type": "cat", "bounds": ["u", "v"]},
            {"name": "c", "class_type": "str"},
            {"name": "d", "class_type": "floatarray", "shape": [2]},
        ],
        responses=[{"name": "f", "class_type": "float"}],
    )
    types = [type(v) for v in op.variables]
    assert types == [IntVariable, CategoricalVariable, StringVariable, ArrayVariable]


def test_variable_is_the_discriminated_type() -> None:
    """``Variable`` applies the default when used directly with a type adapter.

    A dictionary with a ``shape`` and no ``class_type`` is an array variable.
    """
    adapter: TypeAdapter = TypeAdapter(Variable)
    assert type(adapter.validate_python({"name": "x", "bounds": [0, 1]})) is FloatVariable
    assert type(adapter.validate_python({"name": "x", "shape": (2,)})) is ArrayVariable


@pytest.mark.parametrize(
    "variable",
    [
        FloatVariable(name="a"),
        IntVariable(name="b", bounds=(0, 3)),
        CategoricalVariable(name="c", bounds=["u", "v"]),
        CategoricalVariable(name="d", bounds=[1, 2, 3]),
        StringVariable(name="e"),
        ArrayVariable(name="f", shape=(2,)),
    ],
)
def test_round_trip_with_exclude_unset(variable: FloatVariable) -> None:
    """Dumping with ``exclude_unset=True`` keeps the class of every variable type.

    Parameters
    ----------
    variable : FloatVariable
        A variable created without an explicit ``class_type``.
    """
    op = OptProblem(variables=[variable], responses=[{"name": "r"}])
    again = OptProblem.model_validate(op.model_dump(exclude_unset=True))
    assert type(again.variables[0]) is type(variable)


def test_instances_and_round_trip() -> None:
    """A categorical variable instance keeps its class through a plain dump."""
    op = OptProblem(
        variables=[CategoricalVariable(name="b", bounds=["u", "v"])],
        responses=[{"name": "f"}],
    )
    assert type(op.variables[0]) is CategoricalVariable
    again = OptProblem.model_validate(op.model_dump())
    assert type(again.variables[0]) is CategoricalVariable


def test_unknown_class_type_is_rejected() -> None:
    """A ``class_type`` that no variable class defines raises a ``ValueError``."""
    with pytest.raises(ValueError):
        OptProblem(
            variables=[{"name": "x", "class_type": "bogus", "bounds": [0, 1]}],
            responses=[{"name": "f"}],
        )
