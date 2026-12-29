"""One rule to decide which variables, or which elements of a variable, are fixed.

A variable element is fixed when its lower bound equals its upper bound. The
comparison is exact. A tolerance would depend on the units of the variable, and
a user who sets equal bounds stays equal after the same shift and scale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # Only for type hints. standard_evaluator.problem imports this module.
    from standard_evaluator.problem import FloatVariable


def fixed_mask(variable: FloatVariable) -> np.ndarray:
    """Return a flat boolean mask with one entry for each element of a variable.

    The rules are:

    - An element of a float, int or array variable is fixed if its lower bound
      equals its upper bound exactly, and the bounds are finite. A NaN or
      infinite bound is never fixed.
    - A categorical variable has no lower and upper bound. Its ``bounds`` is the
      list of allowed values. It is fixed if the list has exactly one value.
    - A variable without bounds (for example a string variable) is never fixed.

    The mask has one entry for a scalar variable and for a categorical
    variable. For an array variable it has ``prod(shape)`` entries in row-major
    order, the same order that is used to flatten array variables elsewhere.

    Args:
        variable: A variable of an ``OptProblem``.

    Returns:
        Boolean array of shape ``(n_elements,)``. True means the element is fixed.
    """
    if getattr(variable, "class_type", None) == "cat":
        return np.array([len(variable.bounds) == 1], dtype=bool)

    shape = getattr(variable, "shape", None)
    if shape is None:
        shape = ()
    n_elements = int(np.prod(shape))

    bounds = getattr(variable, "bounds", None)
    if bounds is None or bounds[0] is None or bounds[1] is None:
        return np.zeros(n_elements, dtype=bool)

    lower = np.broadcast_to(np.asarray(bounds[0], dtype=float), shape)
    upper = np.broadcast_to(np.asarray(bounds[1], dtype=float), shape)
    # NaN compares as not equal and is not finite, so it is never fixed
    mask = np.isfinite(lower) & (lower == upper)
    return mask.ravel()


def is_fixed(variable: FloatVariable) -> bool:
    """Return True if all elements of a variable are fixed.

    See :func:`fixed_mask` for the rules.

    Args:
        variable: A variable of an ``OptProblem``.

    Returns:
        True if the variable has at least one element and all of them are fixed.
    """
    mask = fixed_mask(variable)
    return bool(mask.size > 0 and mask.all())
