"""Tests for fixed_mask and is_fixed."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import standard_evaluator as se
from standard_evaluator import (
    ArrayVariable,
    CategoricalVariable,
    FloatVariable,
    IntVariable,
    StringVariable,
)
from standard_evaluator.utilities import fixed_mask, is_fixed


def test_exported_from_utilities():
    assert "fixed_mask" in se.utilities.__all__
    assert "is_fixed" in se.utilities.__all__


class TestScalarVariables:
    def test_float_fixed(self):
        var = FloatVariable(name="x", bounds=(2.0, 2.0))
        assert fixed_mask(var).tolist() == [True]
        assert is_fixed(var)

    def test_float_free(self):
        var = FloatVariable(name="x", bounds=(1.0, 2.0))
        assert fixed_mask(var).tolist() == [False]
        assert not is_fixed(var)

    def test_float_default_bounds_are_free(self):
        assert not is_fixed(FloatVariable(name="x"))

    def test_float_tiny_range_is_not_fixed(self):
        # There is no tolerance: a range of 1e-13 is a real range
        var = FloatVariable(name="x", bounds=(1.0, 1.0 + 1e-13))
        assert not is_fixed(var)

    def test_float_small_units_range_is_not_fixed(self):
        var = FloatVariable(name="x", bounds=(0.0, 1e-15))
        assert fixed_mask(var).tolist() == [False]

    def test_int_fixed(self):
        var = IntVariable(name="n", bounds=(3, 3))
        assert fixed_mask(var).tolist() == [True]

    def test_int_free(self):
        var = IntVariable(name="n", bounds=(3, 4))
        assert fixed_mask(var).tolist() == [False]

    def test_nan_bounds_are_never_fixed(self):
        var = FloatVariable(name="x", bounds=(np.nan, np.nan))
        assert fixed_mask(var).tolist() == [False]
        assert not is_fixed(var)

    def test_one_nan_bound_is_not_fixed(self):
        var = FloatVariable(name="x", bounds=(1.0, np.nan))
        assert fixed_mask(var).tolist() == [False]

    @pytest.mark.parametrize("value", [np.inf, -np.inf])
    def test_infinite_equal_bounds_are_not_fixed(self, value):
        var = FloatVariable(name="x", bounds=(value, value))
        assert fixed_mask(var).tolist() == [False]

    def test_string_variable_is_never_fixed(self):
        var = StringVariable(name="s")
        assert var.bounds is None
        assert fixed_mask(var).tolist() == [False]
        assert not is_fixed(var)

    def test_variable_with_none_bounds_is_never_fixed(self):
        var = FloatVariable(name="x", bounds=(0.0, 1.0))
        object.__setattr__(var, "bounds", None)
        assert fixed_mask(var).tolist() == [False]


class TestCategoricalVariables:
    def test_one_value_is_fixed(self):
        var = CategoricalVariable(name="c", bounds=["only"])
        assert fixed_mask(var).tolist() == [True]
        assert is_fixed(var)

    def test_several_values_are_free(self):
        var = CategoricalVariable(name="c", bounds=["a", "b", "c"])
        assert fixed_mask(var).tolist() == [False]
        assert not is_fixed(var)

    def test_two_values_are_free(self):
        var = CategoricalVariable(name="c", bounds=["a", "b"])
        assert not is_fixed(var)

    def test_numeric_categories(self):
        assert is_fixed(CategoricalVariable(name="c", bounds=[1.0]))
        assert not is_fixed(CategoricalVariable(name="c", bounds=[1.0, 2.0]))


class TestArrayVariables:
    def test_fully_fixed_array(self):
        var = ArrayVariable(
            name="a", shape=(2, 3), bounds=(np.full((2, 3), 1.0), np.full((2, 3), 1.0))
        )
        mask = fixed_mask(var)
        assert mask.shape == (6,)
        assert mask.all()
        assert is_fixed(var)

    def test_array_without_fixed_entries(self):
        var = ArrayVariable(name="a", shape=(2, 2), bounds=(-1.0, 1.0))
        assert fixed_mask(var).tolist() == [False] * 4
        assert not is_fixed(var)

    def test_default_bounds_are_free(self):
        var = ArrayVariable(name="a", shape=(3,))
        assert fixed_mask(var).tolist() == [False] * 3

    def test_partly_fixed_array(self):
        lower = np.array([0.0, 1.0, 2.0, 3.0])
        upper = np.array([0.0, 5.0, 2.0, 9.0])
        var = ArrayVariable(name="a", shape=(4,), bounds=(lower, upper))
        assert fixed_mask(var).tolist() == [True, False, True, False]
        assert not is_fixed(var)

    def test_partly_fixed_2d_array_uses_row_major_order(self):
        lower = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
        upper = np.array([[0.0, 2.0, 2.0], [4.0, 4.0, 9.0]])
        var = ArrayVariable(name="a", shape=(2, 3), bounds=(lower, upper))
        assert fixed_mask(var).tolist() == [True, False, True, False, True, False]

    def test_scalar_bounds_apply_to_all_elements(self):
        var = ArrayVariable(name="a", shape=(2, 2), bounds=(3.0, 3.0))
        assert fixed_mask(var).tolist() == [True] * 4
        assert is_fixed(var)

    def test_nan_bounds_in_array_are_not_fixed(self):
        lower = np.array([1.0, np.nan, 2.0])
        upper = np.array([1.0, np.nan, 3.0])
        var = ArrayVariable(name="a", shape=(3,), bounds=(lower, upper))
        assert fixed_mask(var).tolist() == [True, False, False]

    def test_infinite_equal_bounds_in_array_are_not_fixed(self):
        lower = np.array([np.inf, 1.0])
        upper = np.array([np.inf, 1.0])
        var = ArrayVariable(name="a", shape=(2,), bounds=(lower, upper))
        assert fixed_mask(var).tolist() == [False, True]

    def test_mask_is_flat_and_boolean(self):
        var = ArrayVariable(name="a", shape=(2, 2), bounds=(0.0, 1.0))
        mask = fixed_mask(var)
        assert mask.ndim == 1
        assert mask.dtype == bool


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
            st.sampled_from([0.0, 1e-13, 1e-6, 1.0, 100.0]),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_array_mask_equals_exact_bound_equality(pairs):
    lower = np.array([lo for lo, _ in pairs])
    upper = lower + np.array([width for _, width in pairs])
    var = ArrayVariable(name="a", shape=(len(pairs),), bounds=(lower, upper))
    expected = lower == upper
    assert fixed_mask(var).tolist() == expected.tolist()
    assert is_fixed(var) == bool(expected.all())
