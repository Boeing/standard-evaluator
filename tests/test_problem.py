import copy
import pytest
import pandas as pd
import numpy as np
from pydantic import ValidationError
from standard_evaluator import FloatVariable, IntVariable, ArrayVariable
from standard_evaluator import EvaluatorInfo, OptProblem, MAXINT
from standard_evaluator import (
    evaluator_info_to_opt_problem,
    opt_problem_to_evaluator_info,
    CategoricalVariable,
    StringVariable,
)
from standard_evaluator.problem import Variable
from pydantic import TypeAdapter

def test_float_variable():
    my_float_var = FloatVariable(name="dummy")
    # Check that when no bounds are defined we set bounds to [-inf, inf]
    assert my_float_var.bounds[0] == -np.inf
    assert my_float_var.bounds[1] == np.inf
    with pytest.raises(ValueError):
        # Check that is lower bound is larger than upper bound we throw an error
        FloatVariable(name="dummy", bounds=[2.0, 1.0])
    # Check that if bounds are set they are saved correctly
    my_float_var2 = FloatVariable(name="dummy", bounds=[2.0, 4.0])
    assert my_float_var2.bounds[0] == 2.0
    assert my_float_var2.bounds[1] == 4.0

    with pytest.raises(ValueError):
        # Check that if scale is 0. we throw an error
        FloatVariable(name="dummy", scale=0.0)

    with pytest.raises(ValueError):
        # Check that if name contains spaces we throw an error
        FloatVariable(name="dummy 3")

    # Check that we can use an empty name
    my_float_var3 = FloatVariable(name="")
    assert my_float_var3.name == ""

def test_calculate_default_float():
    x1 = FloatVariable(name='x1', bounds=[2.,5])
    print(x1)
    x1.calculate_default()
    assert x1.default == 3.5
    x2 = FloatVariable(name='x2', bounds=[2.,5], default=4.)
    assert x2.default == 4.0
    x2.calculate_default()
    assert x2.default == 3.5
    x3 = FloatVariable(name='x3', bounds=[2.,5], default=4.)
    x3.calculate_default(overwrite=False)
    assert x3.default == 4.0

def test_calculate_default_cat():
    cat = CategoricalVariable(name="cat1", bounds=["x2", "f3", "f1>1"])
    cat.calculate_default()
    assert cat.default == "x2"
    cat2 = CategoricalVariable(name="cat2", bounds=["x2", "f3", "f1>1"], default="f3")
    assert cat2.default == "f3"
    cat2.calculate_default()
    assert cat2.default == "x2"
    cat3 = CategoricalVariable(name="cat3", bounds=["x2", "f3", "f1>1"], default="f3")
    cat3.calculate_default(overwrite=False)
    assert cat3.default == "f3"


def test_categorical_variable():
    my_cat_var = CategoricalVariable(name="x1", bounds=["x1 = 1", 4.3, 6.5])
    assert my_cat_var.bounds == ["x1 = 1", 4.3, 6.5]
    with pytest.raises(ValueError):
        # Check that is lower bound is larger than upper bound we throw an error
        IntVariable(name="dummy", bounds=[2.0, 1.0, "ret"], default="no")

def test_string_variable():
    # A string variable can be constructed with just a name.
    my_str_var = StringVariable(name="s1")
    assert my_str_var.name == "s1"
    assert my_str_var.class_type == "str"
    # Bounds, shift and scale do not apply to string variables.
    assert my_str_var.bounds is None
    assert my_str_var.shift is None
    assert my_str_var.scale is None
    assert my_str_var.default is None

    # A default value can be provided and is stored as given.
    my_str_var2 = StringVariable(name="s2", default="hello")
    assert my_str_var2.default == "hello"

    # Bounds, shift and scale must remain None for string variables.
    with pytest.raises(ValueError):
        StringVariable(name="s3", shift=1.0)
    with pytest.raises(ValueError):
        StringVariable(name="s4", scale=2.0)
    with pytest.raises(ValueError):
        StringVariable(name="s5", bounds=(0.0, 1.0))

    # Names still cannot contain whitespace.
    with pytest.raises(ValueError):
        StringVariable(name="bad name")

    # An empty name is allowed, consistent with the other variable types.
    assert StringVariable(name="").name == ""


def test_calculate_default_string():
    # When no default is set it is filled with an empty string.
    s1 = StringVariable(name="s1")
    s1.calculate_default()
    assert s1.default == ""
    # An existing default is preserved, even with overwrite=True (the default),
    # because a free-form string has no bounds to derive a value from.
    s2 = StringVariable(name="s2", default="preset")
    assert s2.default == "preset"
    s2.calculate_default()
    assert s2.default == "preset"
    # overwrite=False behaves the same: the existing default is kept.
    s3 = StringVariable(name="s3", default="preset")
    s3.calculate_default(overwrite=False)
    assert s3.default == "preset"


def test_string_variable_serialization_roundtrip():
    # A StringVariable should survive a serialize/deserialize round-trip and
    # be reconstructed as a StringVariable via the discriminating class_type.
    original = StringVariable(name="s1", default="hello", description="a note")
    dumped = original.model_dump()
    assert dumped["class_type"] == "str"

    adapter = TypeAdapter(Variable)
    restored = adapter.validate_python(dumped)
    assert isinstance(restored, StringVariable)
    assert restored.name == "s1"
    assert restored.default == "hello"
    assert restored.description == "a note"


def test_opt_problem_with_string_variable():
    s1 = StringVariable(name="s1", default="hello")
    x1 = FloatVariable(name="x1", bounds=[2.0, 5.0])
    y1 = FloatVariable(name="y1", bounds=[2.0, 5.0])
    my_prob = OptProblem(
        name="opt",
        variables=[s1, x1],
        responses=[y1],
        objectives=["y1"],
    )
    assert "s1" in my_prob.variable_names()
    my_prob.calculate_default()
    assert my_prob.variables[0].default == "hello"

    # The string variable must be treated as a fixed variable, i.e. it never
    # gets a Jacobian/gradient row and is excluded from the free variables.
    var_map = my_prob.var_map
    s1_rows = var_map[var_map["name"] == "s1"]
    assert len(s1_rows) == 1
    assert bool(s1_rows["fixed"].iloc[0]) is True
    assert s1_rows["jac_row"].iloc[0] is None
    assert s1_rows["grad_row"].iloc[0] is None

    # Only the free float variable x1 contributes to the free variable count.
    assert my_prob.num_flat_vars == 1


def test_opt_problem_string_variable_as_response_allowed():
    # A string variable is allowed as a response, e.g. an analysis producing a
    # generated file name.
    x1 = FloatVariable(name="x1", bounds=[2.0, 5.0])
    y1 = FloatVariable(name="y1", bounds=[2.0, 5.0])
    sres = StringVariable(name="sres", default="result.txt")
    my_prob = OptProblem(
        name="opt",
        variables=[x1],
        responses=[y1, sres],
        objectives=["y1"],
    )
    assert "sres" in my_prob.response_names()
    assert isinstance(my_prob.responses[1], StringVariable)
    assert my_prob.responses[1].default == "result.txt"


def test_opt_problem_string_variable_as_objective_or_constraint_errors():
    s1 = StringVariable(name="s1", default="hello")
    x1 = FloatVariable(name="x1", bounds=[2.0, 5.0])
    y1 = FloatVariable(name="y1", bounds=[2.0, 5.0])
    sres = StringVariable(name="sres", default="result.txt")
    with pytest.raises(ValueError):
        # A string variable cannot be an objective.
        OptProblem(
            name="opt",
            variables=[s1, x1],
            responses=[y1],
            objectives=["s1"],
        )
    with pytest.raises(ValueError):
        # A string variable cannot be a constraint.
        OptProblem(
            name="opt",
            variables=[s1, x1],
            responses=[y1],
            constraints=["s1"],
        )
    with pytest.raises(ValueError):
        # A string response cannot be an objective either.
        OptProblem(
            name="opt",
            variables=[x1],
            responses=[y1, sres],
            objectives=["sres"],
        )


def test_int_variable():
    my_int_var = IntVariable(name="dummy")
    # Check that when no bounds are defined we set bounds to [-inf, inf]
    assert my_int_var.bounds[0] == -MAXINT
    assert my_int_var.bounds[1] == MAXINT
    with pytest.raises(ValueError):
        # Check that is lower bound is larger than upper bound we throw an error
        IntVariable(name="dummy", bounds=[2.0, 1.0])
    # Check that if bounds are set they are saved correctly
    my_int_var2 = FloatVariable(name="dummy", bounds=[2, 4])
    assert my_int_var2.bounds[0] == 2
    assert my_int_var2.bounds[1] == 4

    with pytest.raises(ValueError):
        # Check that if scale is 0. we throw an error
        IntVariable(name="dummy", scale=0)

def test_calculate_default_int():
    x1 = IntVariable(name='x1', bounds=[2,5])
    x1.calculate_default()
    assert x1.default == 3
    x2 = IntVariable(name='x2', bounds=[2,5], default=4)
    assert x2.default == 4
    x2.calculate_default()
    assert x2.default == 3
    x3 = IntVariable(name='x3', bounds=[2,5], default=4)
    x3.calculate_default(overwrite=False)
    assert x3.default == 4

def test_array_variable():
    my_array_var = ArrayVariable(name="dummy", shape=(2, 3))
    # Check that when no bounds are defined we set bounds to [-inf, inf]
    assert np.all(np.isinf(my_array_var.bounds[0]))
    assert np.all(np.isinf(my_array_var.bounds[1]))
    # make sure the shift and scale are set correctly
    np.testing.assert_array_equal(my_array_var.shift, 0.0 * np.ones(shape=(2, 3)))
    np.testing.assert_array_equal(my_array_var.scale, 1.0 * np.ones(shape=(2, 3)))
    with pytest.raises(ValueError):
        # Check that is lower bound is larger than upper bound we throw an error
        ArrayVariable(name="dummy", bounds=[2.0, 1.0], shape=(3, 2))
    with pytest.raises(ValueError):
        # Check that either shape or default need to be defined
        ArrayVariable(name="dummy")
    # Check that if bounds are set they are saved correctly and expanded to the shape defined
    my_array_var2 = ArrayVariable(
        name="dummy", bounds=[2.0, 4.0], shape=(3, 2), shift=8.0, scale=0.1
    )
    np.testing.assert_array_equal(my_array_var2.bounds[0], 2.0 * np.ones(shape=(3, 2)))
    np.testing.assert_array_equal(my_array_var2.bounds[1], 4.0 * np.ones(shape=(3, 2)))
    # make sure the shift and scale are set correctly
    np.testing.assert_array_equal(my_array_var2.shift, 8.0 * np.ones(shape=(3, 2)))
    np.testing.assert_array_equal(my_array_var2.scale, 0.1 * np.ones(shape=(3, 2)))

    with pytest.raises(ValueError):
        # Check that if scale is 0. we throw an error
        ArrayVariable(name="dummy", scale=0.0, shape=(1, 2))

    # Check that if the default is given we take the shape from it
    default = np.array([[3.2, 6.3, 3.2], [1.2, 1.2, 34.4]])
    my_array_var3 = ArrayVariable(name="x4", default=default, scale=2.3)
    assert my_array_var3.shape == (2, 3)

    with pytest.raises(ValueError):
        # We cannot set the scale to a different shape than default
        ArrayVariable(name="x4", default=default, scale=np.array([2.3]))

    with pytest.raises(ValueError):
        # We cannot set the shift to a different shape than default
        ArrayVariable(name="x4", default=default, shift=np.array([2.3]))

    with pytest.raises(ValueError):
        # We cannot set the bounds to a different shape than default
        ArrayVariable(
            name="x4", default=default, bounds=[np.array([2.3]), np.array([2.3])]
        )

    with pytest.raises(ValueError):
        # We cannot set the shape to a different shape than default
        ArrayVariable(name="x4", default=default, shape=(2,))

    my_array_var4 = ArrayVariable(
        name="dummy",
        default=default,
        bounds=[-default, default],
        shift=8.0 * default,
        scale=0.1 * default,
    )
    np.testing.assert_array_equal(my_array_var4.bounds[0], -default)
    np.testing.assert_array_equal(my_array_var4.bounds[1], default)
    # make sure the shift and scale are set correctly
    np.testing.assert_array_equal(my_array_var4.shift, 8.0 * default)
    np.testing.assert_array_equal(my_array_var4.scale, 0.1 * default)

    with pytest.raises(ValueError):
        # Check that if any element of scale is 0. we throw an error
        ArrayVariable(name="dummy", scale=np.array([3.2, 0.0]), shape=(1, 2))

def test_calculate_default_array():
    # Example lower and upper bound arrays
    lower_bound = np.array([[1, 2], [-np.inf, 4], [5, 4]])
    upper_bound = np.array([[3, 4], [6, np.inf], [np.inf, 8]])
    expected_default = np.array([[2., 3.], [6., 4.], [5., 6.]])
    array1 = ArrayVariable(name="array1", bounds=(lower_bound, upper_bound), shape=lower_bound.shape)
    array1.calculate_default()
    np.testing.assert_array_equal(array1.default, expected_default)
    # Example lower and upper bound arrays
    default = np.array([[1.3, 2.4], [2.1, 4.6], [5.9, 4.3]])
    array2 = ArrayVariable(name="array2", bounds=(lower_bound, upper_bound), default=default)
    array2.calculate_default()
    np.testing.assert_array_equal(array2.default, expected_default)

    array3 = ArrayVariable(name="array3", bounds=(lower_bound, upper_bound), default=default)
    print(array3)
    array3.calculate_default(overwrite=False)
    np.testing.assert_array_equal(array3.default, default)

def test_opt_problem():
    with pytest.raises(ValueError):
        # Check that if if you try to name two inputs the same it throws an error
        OptProblem(name="bla", variables=[{"name": "x0"}, {"name": "x0"}])

    with pytest.raises(ValueError):
        # Check that if if you try to name two outputs the same it throws an error
        OptProblem(
            name="bla",
            variables=[{"name": "x0"}],
            responses=[{"name": "x0"}, {"name": "x0"}],
        )

    with pytest.raises(ValueError):
        # We need to define at least one input
        OptProblem(name="bla", variables=[])

    variables = [
        ArrayVariable(name="x1", default=[[299.3, 243.5]]),
        FloatVariable(name="p2", class_type="float"),
    ]
    responses = [FloatVariable(name="y2", class_type="float")]
    my_prob = OptProblem(
        variables=variables, responses=responses, objectives=["y2"], constraints=["y2"]
    )
    expected = {
        "name": "opt_problem",
        "class_type": "OptProblem",
        "variables": [
            {
                "name": "x1",
                "default": np.array([[299.3, 243.5]]),
                "bounds": None,
                "shift": None,
                "scale": None,
                "units": None,
                "description": "",
                "class_type": "floatarray",
                "shape": (1, 2),
                "options": {},
            },
            {
                "name": "p2",
                "default": None,
                "bounds": (-np.inf, np.inf),
                "shift": 0.0,
                "scale": 1.0,
                "units": None,
                "description": "",
                "class_type": "float",
                "options": {},
            },
        ],
        "responses": [
            {
                "name": "y2",
                "default": None,
                "bounds": (-np.inf, np.inf),
                "shift": 0.0,
                "scale": 1.0,
                "units": None,
                "description": "",
                "class_type": "float",
                "options": {},
            }
        ],
        "objectives": ["y2"],
        "constraints": ["y2"],
        "description": None,
        "cite": None,
        "options": {},
    }
    np.testing.assert_equal(expected, my_prob.model_dump())

    my_prob = OptProblem(
        name="dummy",
        variables=variables,
        responses=responses,
        objectives=["y2"],
        constraints=["y2"],
    )
    expected = {
        "name": "dummy",
        "class_type": "OptProblem",
        "variables": [
            {
                "name": "x1",
                "default": np.array([[299.3, 243.5]]),
                "bounds": None,
                "shift": None,
                "scale": None,
                "units": None,
                "description": "",
                "class_type": "floatarray",
                "shape": (1, 2),
                "options": {},
            },
            {
                "name": "p2",
                "default": None,
                "bounds": (-np.inf, np.inf),
                "shift": 0.0,
                "scale": 1.0,
                "units": None,
                "description": "",
                "class_type": "float",
                "options": {},
            },
        ],
        "responses": [
            {
                "name": "y2",
                "default": None,
                "bounds": (-np.inf, np.inf),
                "shift": 0.0,
                "scale": 1.0,
                "units": None,
                "description": "",
                "class_type": "float",
                "options": {},
            }
        ],
        "objectives": ["y2"],
        "constraints": ["y2"],
        "description": None,
        "cite": None,
        "options": {},
    }
    np.testing.assert_equal(expected, my_prob.model_dump())

    with pytest.raises(ValueError):
        # A variable cannot be a constraint
        OptProblem(
            variables=variables,
            responses=responses,
            objectives=["y2"],
            constraints=["p2"],
        )

    with pytest.raises(ValueError):
        # An element in an array variable cannot be outside the shape
        OptProblem(
            variables=variables,
            responses=responses,
            objectives=["x1[0,3]"],
            constraints=["y2"],
        )

    with pytest.raises(ValueError):
        # You cannot have a constraint that is not a response
        OptProblem(
            variables=variables,
            responses=responses,
            objectives=["y2"],
            constraints=["Hello39"],
        )

    my_prob3 = OptProblem(
        name="dummy",
        variables=variables,
        responses=responses,
        objectives=["x1[0,1]"],
        constraints=["y2"],
    )
    expected = {
        "name": "dummy",
        "class_type": "OptProblem",
        "variables": [
            {
                "name": "x1",
                "default": np.array([[299.3, 243.5]]),
                "bounds": None,
                "shift": None,
                "scale": None,
                "units": None,
                "description": "",
                "class_type": "floatarray",
                "shape": (1, 2),
                "options": {},
            },
            {
                "name": "p2",
                "default": None,
                "bounds": (-np.inf, np.inf),
                "shift": 0.0,
                "scale": 1.0,
                "units": None,
                "description": "",
                "class_type": "float",
                "options": {},
            },
        ],
        "responses": [
            {
                "name": "y2",
                "default": None,
                "bounds": (-np.inf, np.inf),
                "shift": 0.0,
                "scale": 1.0,
                "units": None,
                "description": "",
                "class_type": "float",
                "options": {},
            }
        ],
        "objectives": ["x1[0,1]"],
        "constraints": ["y2"],
        "description": None,
        "cite": None,
        "options": {},
    }
    np.testing.assert_equal(expected, my_prob3.model_dump())

def test_opt_problem_default():
    lower_bound = np.array([[1, 2], [-np.inf, 4], [5, 4]])
    upper_bound = np.array([[3, 4], [6, np.inf], [np.inf, 8]])
    expected_default = np.array([[2., 3.], [6., 4.], [5., 6.]])
    x1 = FloatVariable(name='x1', bounds=[2.,5])
    x2 = IntVariable(name='x2', bounds=[2,5])
    cat = CategoricalVariable(name="cat1", bounds=["x2", "f3", "f1>1"])
    array1 = ArrayVariable(name="array1", bounds=(lower_bound, upper_bound), shape=lower_bound.shape)
    y1 = FloatVariable(name='y1', bounds=[2.,5])
    y2 = IntVariable(name='y2', bounds=[2,5])
    my_prob = OptProblem(name="opt", variables=[x1, x2, cat, array1], responses=[y1, y2], objectives=['y1'], constraints=['y2'])
    my_prob.calculate_default()
    assert my_prob.variables[0].default == 3.5
    assert my_prob.variables[1].default == 3
    assert my_prob.variables[2].default == "x2"
    np.testing.assert_equal(my_prob.variables[3].default, expected_default)

    with pytest.raises(ValidationError):
        my_prob.set_defaults({'x1': 4.0, 'x2': 'sd', 'cat1': 'f3'})


# ---------------------------------------------------------------------------
# Categories of a CategoricalVariable must be unique
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bounds",
    [
        ["a", "a"],
        ["a", "b", "a"],
        [1, 2, 1],
        [1.5, "x", 1.5],
        [["x", 1], ["y", 2], ["x", 1]],  # unhashable values
        [{"k": 1}, {"k": 1}],  # unhashable values
    ],
)
def test_categorical_variable_rejects_repeated_categories(bounds):
    with pytest.raises(ValueError, match="unique"):
        CategoricalVariable(name="cat", bounds=bounds)


def test_categorical_variable_rejects_repeated_categories_on_assignment():
    cat = CategoricalVariable(name="cat", bounds=["a", "b"])
    with pytest.raises(ValueError, match="unique"):
        cat.bounds = ["a", "b", "a"]


@pytest.mark.parametrize(
    "bounds",
    [["a"], ["a", "b", "c"], [1, 2.5, "x"], [["x", 1], ["y", 2]], [{"k": 1}, {"k": 2}]],
)
def test_categorical_variable_accepts_unique_categories(bounds):
    cat = CategoricalVariable(name="cat", bounds=bounds)
    assert cat.bounds == bounds


# ---------------------------------------------------------------------------
# Serialization of ArrayVariable bounds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "lower, upper",
    [
        (-np.inf, 5.0),  # upper bound only, used to be dropped
        (1.0, np.inf),  # lower bound only
        (np.array([-np.inf, -np.inf, -np.inf]), np.array([1.0, np.inf, 3.0])),
        (np.array([0.0, -np.inf, 2.0]), np.array([1.0, 4.0, np.inf])),
        (-1.0, 1.0),
        (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])),  # fixed
    ],
)
def test_array_variable_bounds_survive_round_trip(lower, upper):
    var = ArrayVariable(name="arr", shape=(3,), bounds=(lower, upper))

    restored = ArrayVariable.model_validate(var.model_dump())

    np.testing.assert_array_equal(restored.bounds[0], var.bounds[0])
    np.testing.assert_array_equal(restored.bounds[1], var.bounds[1])


def test_array_variable_default_bounds_are_not_stored():
    var = ArrayVariable(name="arr", shape=(2,))
    assert var.model_dump()["bounds"] is None
    restored = ArrayVariable.model_validate(var.model_dump())
    assert np.all(restored.bounds[0] == -np.inf)
    assert np.all(restored.bounds[1] == np.inf)


def test_array_variable_bounds_survive_json_numpy_round_trip():
    import json_numpy

    var = ArrayVariable(
        name="arr", shape=(2,), bounds=(np.array([-np.inf, 0.0]), np.array([3.0, 4.0]))
    )
    text = json_numpy.dumps(var.model_dump())
    restored = ArrayVariable.model_validate(json_numpy.loads(text))
    np.testing.assert_array_equal(restored.bounds[0], var.bounds[0])
    np.testing.assert_array_equal(restored.bounds[1], var.bounds[1])


def test_uniform_array_bounds_are_stored_as_python_floats():
    var = ArrayVariable(name="arr", shape=(3,), bounds=(-1.0, np.inf))
    stored = var.model_dump()["bounds"]
    assert type(stored[0]) is float and stored[0] == -1.0
    assert type(stored[1]) is float and stored[1] == np.inf


def test_opt_problem_keeps_array_bounds_in_round_trip():
    problem = OptProblem(
        name="p",
        variables=[FloatVariable(name="x", bounds=(0.0, 1.0))],
        responses=[ArrayVariable(name="ra", shape=(2,), bounds=(-np.inf, 7.0))],
        objectives=["x"],
        constraints=["ra[0]"],
    )
    restored = OptProblem.model_validate(problem.model_dump())
    np.testing.assert_array_equal(restored.responses[0].bounds[1], np.array([7.0, 7.0]))
