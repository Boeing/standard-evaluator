import sqlite3
from typing import Any, Callable, Sequence, Union

import numpy as np
import pandas as pd

from standard_evaluator.utilities import concat_w_empty
from standard_evaluator.utilities.cache_utility import (
    CacheOptions,
    _append_new_rows,
    _apply_changes,
    _check_supported_types,
    _check_variables_not_nan,
    _delete_rows,
    _flatten_frame,
    _get_cache_dtypes,
    _na_positions,
    _plan_changes,
    _prepare_sites,
    _read_cache_table,
    _roll_column,
    _unrolled_names,
    _validate_how,
    squared_distances,
)
from standard_evaluator.problem import ArrayVariable, FloatVariable, OptProblem


def _write_rows(
    sites: pd.DataFrame,
    rows: np.ndarray,
    variable: FloatVariable,
    values: Union[pd.Series, Sequence[Any]],
) -> None:
    """Write the values of a response into the given rows of ``sites``.

    Args:
        sites: DataFrame to change in place.
        rows: Boolean array over the rows of ``sites``.
        variable: The response variable.
        values: One value for each selected row. For an array response each
            value is an array.
    """
    if isinstance(variable, ArrayVariable):
        column = np.empty(len(sites), dtype=object)
        if variable.name in sites.columns:
            for position, value in enumerate(sites[variable.name]):
                column[position] = value
        for position, value in zip(np.flatnonzero(rows), values):
            column[position] = value
        sites[variable.name] = column
    else:
        sites.loc[rows, variable.name] = np.asarray(
            values.to_numpy() if hasattr(values, "to_numpy") else values
        )


class cacher:
    """Add caching ability to an evaluator. When evaluating sites the cache
    will be checked to determine if any of the sites have already been evaluated.
    If so, then the cached sites will take their response values from the cache.
    The remaining, uncached sites will be evaluated and added to the cache. The
    cache operates using an underlying SQLite database.

    Array variables and responses are stored unrolled, with a column for each
    element, named like ``'arr[0,1]'``. This is also the format of
    :meth:`get_cache`.
    """

    def __init__(
        self,
        func: Callable,
        opt_problem: OptProblem,
        db_name: str,
        table_name: str = "Design_Data",
        delta: float = 1e-8,
        auto_update: bool = False,
    ) -> None:
        """Initialize the cacher.

        Args:
            func: Function to apply caching to.
            opt_problem: Problem definition as an OptProblem instance.
            db_name: Name of database file to read/write cached sites.
            table_name: Name of the table where site data is stored.
                Defaults to 'Design_Data'.
            delta: Unscaled distance used to determine if two sites are
                duplicate. Defaults to 1e-8.
            auto_update: When True the database will be re-read before
                evaluating sites. Defaults to False.
        """
        # Check the options. This also validates the table name, which is used in SQL
        options = CacheOptions(
            table_name=table_name, delta=delta, auto_update=auto_update
        )
        table_name, delta, auto_update = (
            options.table_name,
            options.delta,
            options.auto_update,
        )

        self._func = func
        self._opt_problem = opt_problem
        self._input_vars = list(self._opt_problem.variables)
        self._response_vars = list(self._opt_problem.responses)

        # Extract variable and response names as strings
        self._variables = [var.name for var in self._input_vars]
        self._responses = [resp.name for resp in self._response_vars]

        # Names of the elements. An array has a name for each of its elements
        self._flat_variables = _unrolled_names(self._input_vars)
        self._flat_responses = _unrolled_names(self._response_vars)

        # Store the number of independents and dependents
        self._num_independent = len(self._variables)
        self._num_dependent = len(self._responses)

        # Build dtypes dict with proper pandas dtypes
        self._dtypes = _get_cache_dtypes(self._opt_problem)

        # Variables used to decide if two sites are duplicates. Categorical
        # variables must match exactly, all others contribute to the distance.
        self._cat_vars = [
            var.name for var in self._input_vars if var.class_type == "cat"
        ]
        self._numeric_vars = [
            name for name in self._flat_variables if name not in self._cat_vars
        ]

        # Store parameters
        self._delta = delta
        self._delta_sq = delta**2
        self._auto_update = auto_update

        # Store database info
        self._table_name = table_name

        # Create empty cache DataFrame with correct dtypes
        self._cache = pd.DataFrame(
            {name: pd.Series(dtype=dtype) for name, dtype in self._dtypes.items()}
        )
        # SQLite rowid of each cached row, in the order of the cache
        self._rowids = np.empty(0, dtype=np.int64)

        # Connect to database
        self._connection = sqlite3.connect(db_name)
        _cursor = self._connection.cursor()

        # Get the number of tables in the database
        n_tables = _cursor.execute(
            "SELECT count(name) "
            "FROM sqlite_master "
            f"WHERE type = 'table' AND name = '{table_name}';"
        ).fetchall()

        if n_tables == [(0,)]:
            # If there are no tables create an empty one
            self._cache.to_sql(table_name, self._connection, index=False)
        else:
            # Read the database otherwise
            self._read_db()

    def __call__(self, sites: pd.DataFrame, **kwargs: Any) -> None:
        """Evaluate sites using the cache for previously evaluated sites.

        The cache table stores all responses of a site, so the cache always
        evaluates all responses. A ``names`` argument is accepted, so that
        callers can pass the same arguments as for an uncached evaluator, but
        it is not passed on to the wrapped function. The caller selects the
        requested responses from ``sites`` afterwards.

        Args:
            sites: Sites to evaluate. Updated in place with all responses.
            **kwargs: Only ``names`` is accepted. Any other keyword argument
                (for example ``std_deviations``) can change the result, so the
                cache would store a wrong value for the site.

        Raises:
            TypeError: If a keyword argument other than ``names`` is given.
        """
        kwargs.pop("names", None)
        if kwargs:
            raise TypeError(
                "cacher got unexpected keyword argument(s): "
                + ", ".join(sorted(kwargs))
                + ". Only 'names' is accepted."
            )

        # Read database if auto update is enabled
        if self._auto_update:
            self._read_db()

        # Convert categorical columns in sites if they exist
        for col, dtype in self._dtypes.items():
            if col in sites.columns and isinstance(dtype, pd.CategoricalDtype):
                sites[col] = pd.Categorical(
                    sites[col], categories=dtype.categories, ordered=dtype.ordered
                )

        # The distance is computed with one value for each element of a variable
        flat_sites = _flatten_frame(sites, self._input_vars)

        # Whether or not a site is cached
        point_cached = [False] * len(sites)
        # Positions in the cache of the sites that are cached
        closest_points = []
        # Determine which sites are cached
        for i in range(len(sites)):
            if self._cache.empty:
                break
            # Compute squared distance between site and cached sites
            distances = self._squared_distances(flat_sites.iloc[i])
            # Determine if site is too close to any cached sites
            if distances.min() < self._delta_sq:
                # If so, mark it as cached and store its position
                point_cached[i] = True
                closest_points.append(distances.idxmin())

        cached_rows = np.array(point_cached, dtype=bool)
        if cached_rows.any():
            # Fill in cached response values
            cached = self._cache.loc[closest_points]
            for response in self._response_vars:
                _write_rows(sites, cached_rows, response, _roll_column(cached, response))

        # Evaluate and cache uncached sites
        not_cached_rows = ~cached_rows
        if not_cached_rows.any():
            # Get sites that need to be evaluated
            need_to_eval = sites.loc[not_cached_rows, self._variables]

            # Evaluate sites
            self._func(need_to_eval)

            # Save sites to the database and to the local cache. The rows are
            # stored with a column for each element of an array.
            new_rows = self._rows_to_store(need_to_eval)
            new_rowids = _append_new_rows(self._connection, self._table_name, new_rows)
            self._add_to_memory(new_rows, new_rowids)

            # Update input dataframe with response values
            for response in self._response_vars:
                _write_rows(
                    sites,
                    not_cached_rows,
                    response,
                    need_to_eval[response.name].reset_index(drop=True)
                    if not isinstance(response, ArrayVariable)
                    else list(need_to_eval[response.name]),
                )

    def _rows_to_store(self, evaluated: pd.DataFrame) -> pd.DataFrame:
        """The evaluated sites as rows of the cache table.

        The values are not converted, so that a response that is NaN stays NaN.

        Args:
            evaluated: Sites with their responses.

        Returns:
            The rows with a column for each element of the variables and responses.
        """
        flat = _flatten_frame(
            evaluated, self._input_vars + self._response_vars
        )
        return flat[self._flat_variables + self._flat_responses]

    def _add_to_memory(
        self, new_rows: pd.DataFrame, new_rowids: Sequence[int]
    ) -> None:
        """Add rows that were written to the database to the local cache.

        Args:
            new_rows: The rows that were written.
            new_rowids: The row ids that the database gave to ``new_rows``, in
                the same order.
        """
        self._cache = concat_w_empty([self._cache, new_rows]).reset_index(drop=True)
        self._rowids = np.concatenate(
            [self._rowids, np.asarray(new_rowids, dtype=np.int64)]
        )

    def _squared_distances(self, site: pd.Series) -> pd.Series:
        """Squared distance between a site and every cached site.

        The distance is computed over the float and int variables. A cached
        site whose categorical values differ from the site gets an infinite
        distance, so it is never treated as a duplicate.

        Args:
            site: One site with a value for every variable element.

        Returns:
            Squared distances, indexed like the cache.
        """
        return squared_distances(
            self._cache, site, self._numeric_vars, self._cat_vars
        )

    def add_sites(self, sites: pd.DataFrame, overwrite: bool = False) -> int:
        """Add sites with known responses to the cache.

        The sites are written to the database and to the in-memory cache, so
        the evaluator uses them at once. All checks run before anything is
        written, so a failed check adds no rows.

        Args:
            sites: DataFrame with a column for every variable and every
                response. An array variable has one column that holds an array
                in each row. Extra columns are ignored and the DataFrame is not
                changed. A response may be NaN. Then the evaluator returns NaN
                for that site and does not evaluate it.
            overwrite: What to do with a site that is already in the cache, or
                that appears more than once in ``sites`` (see ``delta`` in
                :meth:`__init__`). When False (default) the duplicate is skipped
                and the first responses are kept. When True the responses of the
                cached site are replaced, and the last of several duplicates in
                ``sites`` wins. The variable values of the cached site are not
                changed.

        Returns:
            The number of rows that were written. These are the new rows and,
            with ``overwrite``, the rows with replaced responses.

        Raises:
            TypeError: If ``sites`` is not a DataFrame.
            ValueError: If a column is missing, a value cannot be converted to
                the type of its variable, a variable is NaN, or a variable or
                response is not of type float, int, categorical or an array of
                floats.
        """
        _check_supported_types(self._opt_problem)

        # Read database if auto update is enabled
        if self._auto_update:
            self._read_db()

        prepared = _prepare_sites(sites, self._opt_problem, self._dtypes)
        _check_variables_not_nan(prepared, self._flat_variables)

        updates, new_rows = _plan_changes(
            prepared,
            self._cache,
            self._numeric_vars,
            self._cat_vars,
            self._flat_responses,
            self._delta,
            overwrite,
        )
        if not updates and new_rows.empty:
            return 0

        new_rowids = _apply_changes(
            self._connection, self._table_name, self._rowids, updates, new_rows
        )

        # Update the local cache with what was written to the database
        for position, responses in updates.items():
            for name, value in responses.items():
                self._cache.iloc[position, self._cache.columns.get_loc(name)] = value
        self._add_to_memory(new_rows, new_rowids)
        return len(updates) + len(new_rows)

    def drop_na_sites(self, how: str = "any") -> int:
        """Delete sites with missing responses from the cache.

        A site with missing responses is returned as it is by the evaluator.
        Delete it, so that the site is evaluated again. Missing responses come
        from failed evaluations, or from sites that were added without
        responses.

        Args:
            how: ``'any'`` (default) deletes a site if at least one response is
                missing. ``'all'`` deletes a site only if all responses are
                missing. An array response counts with all of its elements.

        Returns:
            The number of sites that were deleted.

        Raises:
            ValueError: If ``how`` is not ``'any'`` or ``'all'``.
        """
        _validate_how(how)

        # Read database if auto update is enabled
        if self._auto_update:
            self._read_db()

        positions = _na_positions(self._cache, self._flat_responses, how)
        if len(positions) == 0:
            return 0
        _delete_rows(self._connection, self._table_name, self._rowids[positions])
        keep = np.ones(len(self._cache), dtype=bool)
        keep[positions] = False
        self._cache = self._cache.loc[keep].reset_index(drop=True)
        self._rowids = self._rowids[keep]
        return len(positions)

    def get_cache(self) -> pd.DataFrame:
        """Return a copy of the current cache.

        The copy has a column for each element of a variable or response.
        Array variables are unrolled, with names like ``'arr[0,1]'``.
        """
        return self._cache.copy(deep=True)

    def _read_db(self):
        """Read cached sites from the database and apply correct dtypes."""
        # Read database and convert column types. This is really only needed
        # with mixed column types. Especially categorical columns
        self._cache, self._rowids = _read_cache_table(
            self._connection, self._table_name, self._dtypes
        )

    def __del__(self):
        # Close connection to database
        self._connection.close()
