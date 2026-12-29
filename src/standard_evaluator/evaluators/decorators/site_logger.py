from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from standard_evaluator.problem import ArrayVariable, OptProblem
from standard_evaluator.utilities import concat_w_empty, generate_names


def _copy_arrays(sites: pd.DataFrame) -> pd.DataFrame:
    """Copy a DataFrame including the arrays that are stored in its cells.

    ``DataFrame.copy`` does not copy the objects in the cells. A log that kept
    the arrays of the caller would change when the caller changes an array.

    Args:
        sites: The DataFrame to copy.

    Returns:
        A copy of ``sites`` that shares no array with ``sites``.
    """
    copied = sites.copy()
    for column in copied.columns:
        values = sites[column]
        if values.dtype != object or not any(isinstance(v, np.ndarray) for v in values):
            continue
        cells = np.empty(len(values), dtype=object)
        for position, value in enumerate(values):
            cells[position] = value.copy() if isinstance(value, np.ndarray) else value
        copied[column] = cells
    return copied


def _unroll_array_columns(
    sites: pd.DataFrame, array_variables: List[ArrayVariable]
) -> pd.DataFrame:
    """Replace the array columns by a column for each element.

    The other columns keep their place. An element column is named like
    ``'arr[0,1]'``. A cell that is a single missing value, for example because the
    response was not evaluated, gives missing values for all elements.

    Args:
        sites: Sites with an array in each cell of an array column.
        array_variables: The array variables and responses whose columns are
            unrolled.

    Returns:
        A new DataFrame with the same index and a column for each element of
        an array variable.

    Raises:
        ValueError: If a cell has a different number of elements than the variable.
    """
    shapes = {var.name: var.shape for var in array_variables}
    columns = {}
    for name in sites.columns:
        if name not in shapes:
            columns[name] = sites[name]
            continue
        element_names = generate_names(name, shapes[name])
        rows = []
        for value in sites[name]:
            if np.ndim(value) == 0 and pd.isna(value):
                rows.append(np.full(len(element_names), np.nan))
                continue
            flat = np.asarray(value, dtype=float).reshape(-1)
            if flat.size != len(element_names):
                raise ValueError(
                    f"Column '{name}' has {len(element_names)} elements, but a logged "
                    f"site has a value with {flat.size} elements."
                )
            rows.append(flat)
        data = np.vstack(rows) if rows else np.empty((0, len(element_names)))
        for position, element_name in enumerate(element_names):
            columns[element_name] = pd.Series(data[:, position], index=sites.index)
    return pd.DataFrame(columns, index=sites.index)


class site_logger:
    """Decorator that keeps track of evaluated sites in the order they were
    evaluated. Logged sites can be accessed using the :meth:`get_log` method.
    Note that this will not check for duplicate sites.

    Array variables and array responses are logged as arrays, one in each cell.
    The log keeps its own copy of the arrays, so changing an array later does not
    change the log.
    """

    def __init__(
        self, func: Callable, opt_problem: Optional[OptProblem] = None
    ) -> None:
        """Initialize the site logger.

        Args:
            func: Function to log evaluated sites of.
            opt_problem: Problem definition. It is needed to unroll arrays with
                ``get_log(unrolled=True)``.
        """
        self._func = func
        self._opt_problem = opt_problem
        self._sites = pd.DataFrame()
        self._n_calls = 0

    def __call__(self, sites: pd.DataFrame, **kwargs) -> None:
        """Evaluate responses and log sites.

        Args:
            sites: Sites to be evaluated.
            **kwargs: Additional keyword arguments.
        """
        # Evaluate sites
        self._func(sites, **kwargs)

        # Increment number of evaluations and save current length for indexing
        self._n_calls += 1
        ind = len(self._sites)

        # Log sites that were just evaluated and store the call number. The log
        # gets its own copy of the arrays in the sites.
        self._sites = concat_w_empty([self._sites, _copy_arrays(sites)])
        self._sites.loc[ind:, "call_num"] = self._n_calls

    def get_log(self, unrolled: bool = False) -> pd.DataFrame:
        """Get all the sites that have been logged.

        Args:
            unrolled: When False (default) an array variable or response is one
                column that holds an array in each row. When True it is
                unrolled, with a column for each element, named like
                ``'arr[0,1]'``. The unrolled log contains only numbers, so it
                can be saved to a CSV file.

        Returns:
            pd.DataFrame: Copy of the logged sites. Changing it, including the
            arrays in it, does not change the log.

        Raises:
            ValueError: If ``unrolled`` is True and the logger was created
                without an ``opt_problem``.
        """
        log = _copy_arrays(self._sites)
        if not unrolled:
            return log

        if self._opt_problem is None:
            raise ValueError(
                "The unrolled log needs the problem definition. Create the "
                "site_logger with the opt_problem argument."
            )
        array_variables = [
            var
            for var in list(self._opt_problem.variables)
            + list(self._opt_problem.responses)
            if isinstance(var, ArrayVariable)
        ]
        return _unroll_array_columns(log, array_variables)
