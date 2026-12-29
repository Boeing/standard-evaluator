# Utilities to help convert an opt_problem into a fully defined state
from typing import Any, Tuple, Dict

from standard_evaluator.problem import OptProblem
from standard_evaluator.utilities.fixed_variables import is_fixed


def get_opt_problem_constant_vars(problem: OptProblem) -> Dict[int, Tuple[str, Any]]:
    """Determines the constant variables of a given OptProblem.

    A variable is constant if all of its elements are fixed (see
    :func:`standard_evaluator.utilities.fixed_mask`). Its lower and upper bounds
    are exactly equal, or, for a categorical variable, it has exactly one
    allowed value. A partly fixed array variable is not constant, because the
    variable as a whole still has free elements.

    Args:
        problem: An instance of OptProblem.

    Returns:
        A dict with constant variable indices as keys and (name, value)
        tuples as values. The value is a float or int for a scalar variable,
        the single category for a categorical variable and the array of fixed
        values for an array variable.
    """
    constant_var_dict = {}

    for var_idx, var in enumerate(problem.variables):
        if is_fixed(var):
            # For all variable types the fixed value is the first bound. For a
            # categorical variable this is the only category.
            constant_var_dict[var_idx] = (var.name, var.bounds[0])

    return constant_var_dict
