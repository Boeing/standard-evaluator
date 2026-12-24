"""Structural checks for an :class:`~standard_evaluator.problem.OptProblem`."""

import re
from typing import Iterable, List, Optional, Tuple

import numpy as np

from standard_evaluator.problem import OptProblem, Variable

_INDEX_RE = re.compile(r"\[([^\]]*)\]")


def _split_element_name(name: str) -> Tuple[str, Optional[Tuple[int, ...]]]:
    """Split a flattened element name into its base name and index tuple.

    Constraints reference responses by flattened element name. A scalar response
    ``r`` is referenced as ``"r"``. An element of an array response ``ra`` is
    referenced as ``"ra[0]"``, ``"ra[1,2]"`` (the form that SE generates) or
    ``"ra[1][2]"``.

    :param name: The flattened element name, e.g. ``"r"``, ``"ra[0]"``, ``"ra[1,2]"``.
    :type name: str
    :return: A tuple ``(base_name, index)`` where ``index`` is ``None`` for a scalar
        reference or an integer tuple such as ``(0,)`` / ``(1, 2)`` for an array element.
    :rtype: Tuple[str, Optional[Tuple[int, ...]]]
    :raises ValueError: If an index in brackets is not an integer.
    """
    base = name.split("[", 1)[0]
    parts = [
        part.strip()
        for group in _INDEX_RE.findall(name)
        for part in group.split(",")
    ]
    try:
        idx = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(
            f"check_opt_prob: '{name}' has an index that is not an integer."
        ) from exc
    return base, (idx if idx else None)


def _constraint_element_has_finite_bound(
    variable: Variable, index: Optional[Tuple[int, ...]]
) -> bool:
    """Return whether the referenced response element has at least one finite bound.

    Handles scalar bounds (``FloatVariable`` / ``IntVariable``: ``(lb, ub)`` numbers)
    and array bounds (``ArrayVariable``: ``(lb_array, ub_array)``). For an array
    reference, only the specific element identified by ``index`` is inspected, so a
    constraint on an unbounded element is not rescued by a bounded sibling element.
    Categorical variables have no numeric bounds, so they never have a finite bound.

    :param variable: The response variable referenced by the constraint.
    :type variable: standard_evaluator.problem.Variable
    :param index: ``None`` for a scalar response, or an integer tuple identifying the
        array element (e.g. ``(0,)`` or ``(1, 2)``).
    :type index: Optional[Tuple[int, ...]]
    :return: ``True`` if the element's lower or upper bound is finite, ``False`` otherwise.
    :rtype: bool
    :raises ValueError: If ``index`` does not identify an element of the response.
    """
    if getattr(variable, "class_type", None) == "cat":
        return False
    bounds = getattr(variable, "bounds", None)
    if bounds is None:
        return False
    try:
        lb, ub = bounds
    except (TypeError, ValueError):
        return False

    if index is None:
        lb_val, ub_val = np.asarray(lb), np.asarray(ub)
        if lb_val.size != 1 or ub_val.size != 1:
            raise ValueError(
                f"check_opt_prob: '{variable.name}' is an array response. "
                "Reference an element, for example 'name[0]'."
            )
    else:
        try:
            lb_val = np.asarray(lb)[index]
            ub_val = np.asarray(ub)[index]
        except IndexError as exc:
            raise ValueError(
                f"check_opt_prob: index {list(index)} is outside of the shape of "
                f"response '{variable.name}'."
            ) from exc

    return bool(
        np.isfinite(float(np.squeeze(lb_val))) or np.isfinite(float(np.squeeze(ub_val)))
    )


def _check_no_dunder_names(
    variable_names: Iterable[str], response_names: Iterable[str]
) -> None:
    """Validate that no variable or response name starts with ``__``.

    :param variable_names: The variable names to check.
    :type variable_names: Iterable[str]
    :param response_names: The response names to check.
    :type response_names: Iterable[str]
    :return: ``None``.
    :rtype: None
    :raises ValueError: If a variable or response name begins with a double underscore.
    """
    for kind, names in (("variable", variable_names), ("response", response_names)):
        for name in names:
            if name.startswith("__"):
                raise ValueError(
                    f"check_opt_prob: {kind} name '{name}' must not start with '__'."
                )


def _check_objectives(
    objectives: Iterable[str],
    variable_names: Iterable[str],
    response_names: Iterable[str],
) -> None:
    """Validate that objectives exist and each references a variable or response.

    :param objectives: The objective names to validate.
    :type objectives: Iterable[str]
    :param variable_names: The defined variable names.
    :type variable_names: Iterable[str]
    :param response_names: The defined response names.
    :type response_names: Iterable[str]
    :return: ``None``.
    :rtype: None
    :raises ValueError: If no objective is defined, or an objective does not reference
        a defined variable or response.
    """
    if not objectives:
        raise ValueError("check_opt_prob: at least one objective must be defined.")

    defined = set(variable_names) | set(response_names)
    for objective in objectives:
        base, _ = _split_element_name(objective)
        if objective not in defined and base not in defined:
            raise ValueError(
                f"check_opt_prob: objective '{objective}' is not a defined "
                "variable or response."
            )


def _check_constraints(
    constraints: Iterable[str], responses: Iterable[Variable]
) -> None:
    """Validate that each constraint references a bounded response element.

    :param constraints: The constraint names (flattened element names) to validate.
    :type constraints: Iterable[str]
    :param responses: The response variables defined in the problem.
    :type responses: Iterable[standard_evaluator.problem.Variable]
    :return: ``None``.
    :rtype: None
    :raises ValueError: If a constraint does not reference a defined response, or the
        referenced response element has no finite bound.
    """
    response_by_name = {resp.name: resp for resp in responses}
    for constraint in constraints:
        base, index = _split_element_name(constraint)
        if base not in response_by_name:
            raise ValueError(
                f"check_opt_prob: constraint '{constraint}' is not a defined response."
            )
        if not _constraint_element_has_finite_bound(response_by_name[base], index):
            raise ValueError(
                f"check_opt_prob: constraint '{constraint}' references a response "
                "with no finite bound. Define a lower or upper bound on the response."
            )


def check_opt_prob(opt_prob: OptProblem) -> None:
    """Validate the structural correctness of an optimization problem.

    Accepts any :class:`standard_evaluator.problem.OptProblem`, including a
    subclass. The following structural rules are enforced:

    - No variable or response name begins with a double underscore (``__``).
    - At least one objective is defined.
    - Every objective references a defined variable or response.
    - Every constraint references a defined response element whose bound is finite
      on at least one side.

    :param opt_prob: The optimization problem to validate.
    :type opt_prob: standard_evaluator.problem.OptProblem
    :return: ``None``.
    :rtype: None
    :raises TypeError: If ``opt_prob`` is not a ``standard_evaluator`` ``OptProblem``.
    :raises ValueError: If any structural rule is violated.
    """
    if not isinstance(opt_prob, OptProblem):
        raise TypeError(
            "check_opt_prob expects an OptProblem instance. "
            f"Received a {type(opt_prob).__name__} instead."
        )

    variable_names: List[str] = opt_prob.variable_names()
    response_names: List[str] = opt_prob.response_names()

    _check_no_dunder_names(variable_names, response_names)
    _check_objectives(opt_prob.objectives, variable_names, response_names)
    _check_constraints(opt_prob.constraints, opt_prob.responses)
