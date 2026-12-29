"""Utilities to read from, add sites to and clean the SQLite cache of an evaluator.

The cache stores one row for each evaluated site. A row holds the values of all
variables and all responses. Array variables and responses are stored unrolled,
with a column for each element, named like ``'arr[0,1]'``. This keeps the
database plain: every column is a float, an integer or a category.

The helpers in this module are shared by the
:class:`~standard_evaluator.evaluators.decorators.cache.cacher` decorator and by
the functions :func:`add_sites_to_cache` and :func:`drop_na_sites_from_cache`, so
that all of them use the same data types and the same rule for duplicate sites.
"""

import re
import sqlite3
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from standard_evaluator.problem import ArrayVariable, FloatVariable, OptProblem
from standard_evaluator.utilities.se_arrays import generate_names
from standard_evaluator.utilities.utility import concat_w_empty

_SUPPORTED_CLASS_TYPES = ("float", "int", "cat", "floatarray")
_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ROWID_COLUMN = "__rowid__"


class CacheOptions(BaseModel):
    """Options of the cache of an evaluator.

    Pass an instance as the ``cache_options`` argument of an evaluator. A
    dictionary with the same keys is accepted as well and is converted to this
    class. The values are checked when the options are created, so a misspelled
    option or an invalid value fails at once.

    Example:
        >>> options = CacheOptions(delta=1e-6, auto_update=True)
        >>> evaluator = MyEvaluator(opt_problem=problem, cache="cache.db",
        ...                         cache_options=options)  # doctest: +SKIP
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    table_name: str = Field(
        default="Design_Data",
        pattern=_TABLE_NAME_RE.pattern,
        description="Name of the table in the database where the sites are stored. "
        "Use letters, digits and underscores, and do not start with a digit.",
    )
    delta: float = Field(
        default=1e-8,
        ge=0.0,
        allow_inf_nan=False,
        description="Unscaled distance used to determine if two sites are duplicate. "
        "Sites that are closer than this on the float and int variables, and have "
        "equal categorical values, are the same site.",
    )
    auto_update: bool = Field(
        default=False,
        description="When True the database is read again before evaluating sites. "
        "This is useful if another process modifies the database concurrently.",
    )

    @classmethod
    def coerce(
        cls, value: Union[None, "CacheOptions", Dict[str, Any]]
    ) -> "CacheOptions":
        """Turn the ``cache_options`` argument of an evaluator into ``CacheOptions``.

        Args:
            value: ``None`` for the defaults, a ``CacheOptions`` instance, or a
                dictionary with option names as keys.

        Returns:
            The options.

        Raises:
            TypeError: If ``value`` is none of these.
            pydantic.ValidationError: If an option is unknown or invalid. It is
                a subclass of ``ValueError``.
        """
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls.model_validate(value)
        raise TypeError(
            "cache_options must be a CacheOptions instance, a dictionary or None. "
            f"Received a {type(value).__name__} instead."
        )


# ----------------------------------------------------------------------------
# Names and types
# ----------------------------------------------------------------------------
def _unrolled_names(variables: Sequence[FloatVariable]) -> List[str]:
    """Names of the elements of the variables. Arrays get a name for each element.

    Args:
        variables: The variables or responses.

    Returns:
        The names in the order of ``variables``. An array variable gives the
        names of its elements, for example ``'arr[0,1]'``.
    """
    names: List[str] = []
    for var in variables:
        if isinstance(var, ArrayVariable):
            names.extend(generate_names(var.name, var.shape))
        else:
            names.append(var.name)
    return names


def _get_cache_dtypes(opt_problem: OptProblem) -> Dict[str, object]:
    """Return the pandas dtype of each variable and response element in the cache.

    Args:
        opt_problem: Problem definition.

    Returns:
        Dictionary with the names of the variable and response elements as keys.
        Categorical entries get an ordered ``CategoricalDtype``, integer entries
        ``Int64`` and all other entries, including each element of an array,
        ``float64``.
    """
    dtypes: Dict[str, object] = {}
    for var in list(opt_problem.variables) + list(opt_problem.responses):
        if var.class_type == "cat":
            dtypes[var.name] = pd.CategoricalDtype(
                categories=var.bounds, ordered=True
            )
        elif var.class_type == "int":
            dtypes[var.name] = "Int64"
        elif isinstance(var, ArrayVariable):
            for name in generate_names(var.name, var.shape):
                dtypes[name] = "float64"
        else:
            dtypes[var.name] = "float64"
    return dtypes


def _check_supported_types(opt_problem: OptProblem) -> None:
    """Raise ``ValueError`` if a variable or response cannot be stored.

    Args:
        opt_problem: Problem definition.

    Raises:
        ValueError: If the class type of a variable or response is not
            ``float``, ``int``, ``cat`` or an array of floats.
    """
    for var in list(opt_problem.variables) + list(opt_problem.responses):
        if var.class_type not in _SUPPORTED_CLASS_TYPES:
            raise ValueError(
                f"Cannot add sites to the cache: '{var.name}' has class_type "
                f"'{var.class_type}'. Only {list(_SUPPORTED_CLASS_TYPES)} are supported."
            )


def _validate_table_name(table_name: str) -> None:
    """Raise ``ValueError`` if the table name is not a plain SQL identifier.

    Args:
        table_name: Name of the cache table.

    Raises:
        ValueError: If ``table_name`` is not a string with letters, digits and
            underscores that does not start with a digit.
    """
    if not isinstance(table_name, str) or not _TABLE_NAME_RE.match(table_name):
        raise ValueError(
            f"Invalid table name {table_name!r}. Use letters, digits and "
            "underscores, and do not start with a digit."
        )


def _quote(name: str) -> str:
    """Quote an SQL identifier. Names of array elements contain brackets.

    Args:
        name: The identifier, for example a column name.

    Returns:
        The name in double quotes, with double quotes in the name doubled.
    """
    return '"' + name.replace('"', '""') + '"'


def _validate_how(how: str) -> None:
    """Check the ``how`` argument of the functions that drop sites with NA values.

    Args:
        how: ``"any"`` or ``"all"``.

    Raises:
        ValueError: If ``how`` is not ``"any"`` or ``"all"``.
    """
    if how not in ("any", "all"):
        raise ValueError(f"how must be 'any' or 'all', but it is {how!r}.")


# ----------------------------------------------------------------------------
# Converting sites
# ----------------------------------------------------------------------------
def _flatten_frame(
    sites: pd.DataFrame, variables: Sequence[FloatVariable]
) -> pd.DataFrame:
    """Unroll array variables into a column for each element.

    Only the variables that are columns of ``sites`` are used. The rows keep
    their order. The index is reset.

    Args:
        sites: Sites with a column for each variable.
        variables: The variables to read from ``sites``.

    Returns:
        A new DataFrame with a column for each scalar variable and a column for
        each element of an array variable.

    Raises:
        ValueError: If the value of an array variable has the wrong number of
            elements.
    """
    columns: Dict[str, object] = {}
    for var in variables:
        if var.name not in sites.columns:
            continue
        values = sites[var.name].reset_index(drop=True)
        if isinstance(var, ArrayVariable):
            names = generate_names(var.name, var.shape)
            rows = []
            for value in values:
                flat = np.asarray(value, dtype=float).reshape(-1)
                if flat.size != len(names):
                    raise ValueError(
                        f"Column '{var.name}' has {len(names)} elements, but a site has "
                        f"a value with {flat.size} elements."
                    )
                rows.append(flat)
            data = np.vstack(rows) if rows else np.empty((0, len(names)))
            for position, name in enumerate(names):
                columns[name] = data[:, position]
        else:
            columns[var.name] = values
    return pd.DataFrame(columns)


def _roll_column(
    flat: pd.DataFrame, variable: FloatVariable
) -> Union[pd.Series, List[np.ndarray]]:
    """The values of a variable from an unrolled DataFrame, one value for each row.

    An array variable gives a list with an array of the right shape for each row.

    Args:
        flat: DataFrame with a column for each element of an array variable.
        variable: The variable to read.

    Returns:
        For an array variable a list with one array of shape ``variable.shape``
        for each row. Otherwise the column of the variable.
    """
    if isinstance(variable, ArrayVariable):
        names = generate_names(variable.name, variable.shape)
        data = flat[names].to_numpy(dtype=float)
        return [row.reshape(variable.shape) for row in data]
    return flat[variable.name]


def _convert_column(name: str, values: pd.Series, dtype: object) -> pd.Series:
    """Convert one column to the cache dtype and check the values.

    Args:
        name: Name of the column, used in error messages.
        values: The values to convert.
        dtype: The cache dtype: a ``CategoricalDtype``, ``"Int64"`` or ``"float64"``.

    Returns:
        The converted column with the index of ``values``.

    Raises:
        ValueError: For an unknown category, a non-integer value in an int
            column, or a non-numeric value in a float or int column.
    """
    if isinstance(dtype, pd.CategoricalDtype):
        unknown = values.notna() & ~values.isin(list(dtype.categories))
        if unknown.any():
            bad = values[unknown].unique().tolist()
            raise ValueError(
                f"Column '{name}' has values that are not allowed categories: {bad}. "
                f"Allowed categories are {list(dtype.categories)}."
            )
        return pd.Series(
            pd.Categorical(
                values, categories=dtype.categories, ordered=dtype.ordered
            ),
            index=values.index,
            name=name,
        )

    try:
        numeric = pd.to_numeric(values, errors="raise").astype("float64")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Column '{name}' has non-numeric values: {exc}") from exc

    if dtype == "Int64":
        finite = numeric.notna()
        if (finite & ~np.isfinite(numeric)).any():
            raise ValueError(f"Column '{name}' has infinite values.")
        non_integer = finite & (numeric != numeric.round())
        if non_integer.any():
            bad = numeric[non_integer].unique().tolist()
            raise ValueError(
                f"Column '{name}' is an integer variable but has non-integer values: {bad}"
            )
        return numeric.astype("Int64")
    return numeric


def _prepare_sites(
    sites: pd.DataFrame, opt_problem: OptProblem, dtypes: Dict[str, object]
) -> pd.DataFrame:
    """Select the variable and response columns and convert them to cache dtypes.

    Array variables and responses are unrolled, with a column for each element.
    Sites that already have these columns are accepted as well. The input
    DataFrame is not changed.

    Args:
        sites: The sites to prepare.
        opt_problem: Problem definition.
        dtypes: Cache dtype of each variable and response element, see
            :func:`_get_cache_dtypes`.

    Returns:
        A new DataFrame with a column for each key of ``dtypes``, in that order,
        and a RangeIndex.

    Raises:
        TypeError: If ``sites`` is not a DataFrame.
        ValueError: If a column is missing or a value cannot be converted.
    """
    if not isinstance(sites, pd.DataFrame):
        raise TypeError(
            f"sites must be a pandas DataFrame. Received a {type(sites).__name__} instead."
        )
    variables = list(opt_problem.variables) + list(opt_problem.responses)
    names = list(dtypes)
    if all(name in sites.columns for name in names):
        selected = sites[names].reset_index(drop=True)
    else:
        missing = [var.name for var in variables if var.name not in sites.columns]
        if missing:
            raise ValueError(f"sites is missing required columns: {missing}")
        selected = _flatten_frame(sites, variables)
    converted = {
        name: _convert_column(name, selected[name], dtypes[name]) for name in names
    }
    return pd.DataFrame(converted, columns=names)


def _check_variables_not_nan(sites: pd.DataFrame, variables: Sequence[str]) -> None:
    """Raise ``ValueError`` if a variable column has a missing value.

    Args:
        sites: Prepared sites.
        variables: Names of the variable columns to check.

    Raises:
        ValueError: If one of the columns has a NaN.
    """
    missing = sites[list(variables)].isna()
    if missing.any(axis=None):
        columns = [name for name in variables if missing[name].any()]
        raise ValueError(f"Variable columns must not contain NaN. Found NaN in: {columns}")


# ----------------------------------------------------------------------------
# Finding duplicates
# ----------------------------------------------------------------------------
def squared_distances(
    known: pd.DataFrame,
    site: pd.Series,
    numeric_vars: Sequence[str],
    cat_vars: Sequence[str],
) -> pd.Series:
    """Squared distance between a site and every known site.

    The distance is computed over the float and int variables. A known site
    whose categorical values differ from the site gets an infinite distance,
    so it is never treated as a duplicate.

    Args:
        known: Known sites with a column for each variable element.
        site: One site with a value for every variable element.
        numeric_vars: Names of the float and int variable elements.
        cat_vars: Names of the categorical variables.

    Returns:
        Squared distances, indexed like ``known``.
    """
    distances = pd.Series(0.0, index=known.index)
    for name in numeric_vars:
        diff = known[name].astype(float) - float(site[name])
        distances = distances + diff**2
    for name in cat_vars:
        different = known[name].astype(object) != site[name]
        distances[different.to_numpy()] = np.inf
    return distances


def _match_sites(
    candidates: pd.DataFrame,
    cache: pd.DataFrame,
    numeric_vars: Sequence[str],
    cat_vars: Sequence[str],
    delta: float,
) -> np.ndarray:
    """Find the cached site or earlier candidate that each candidate duplicates.

    A candidate is a duplicate if a cached site, or an earlier candidate that is
    new, has a squared distance less than ``delta**2`` on the float and int
    variables and equal categorical values.

    Args:
        candidates: Prepared sites (see :func:`_prepare_sites`).
        cache: Sites that are already in the cache.
        numeric_vars: Names of the float and int variable elements.
        cat_vars: Names of the categorical variables.
        delta: Distance below which two sites are the same.

    Returns:
        Integer array with one entry for each candidate. It is -1 for a new
        site. Otherwise it is the position of the duplicate in the cache. A
        value of ``len(cache) + k`` means that the candidate duplicates
        candidate ``k``, which is a new site.
    """
    variables = list(numeric_vars) + list(cat_vars)
    delta_sq = delta**2
    n_cached = len(cache)
    known = concat_w_empty([cache[variables], candidates[variables]]).reset_index(
        drop=True
    )
    active = np.zeros(len(known), dtype=bool)
    active[:n_cached] = True

    target = np.full(len(candidates), -1, dtype=int)
    for i in range(len(candidates)):
        position = n_cached + i
        if active.any():
            distances = squared_distances(
                known.loc[active], known.iloc[position], numeric_vars, cat_vars
            )
            if distances.min() < delta_sq:
                target[i] = int(distances.idxmin())
                continue
        active[position] = True
    return target


def _find_new_sites(
    candidates: pd.DataFrame,
    cache: pd.DataFrame,
    numeric_vars: Sequence[str],
    cat_vars: Sequence[str],
    delta: float,
) -> np.ndarray:
    """Find the candidate sites that are not duplicates.

    The first of several duplicate candidates is kept. See :func:`_match_sites`.

    Args:
        candidates: Prepared sites (see :func:`_prepare_sites`).
        cache: Sites that are already in the cache.
        numeric_vars: Names of the float and int variable elements.
        cat_vars: Names of the categorical variables.
        delta: Distance below which two sites are the same.

    Returns:
        Boolean array with one entry for each candidate. True means new.
    """
    return _match_sites(candidates, cache, numeric_vars, cat_vars, delta) < 0


def _plan_changes(
    candidates: pd.DataFrame,
    cache: pd.DataFrame,
    numeric_vars: Sequence[str],
    cat_vars: Sequence[str],
    response_names: Sequence[str],
    delta: float,
    overwrite: bool,
) -> Tuple[Dict[int, pd.Series], pd.DataFrame]:
    """Decide which candidates are inserted and which cached rows are overwritten.

    Without ``overwrite`` a duplicate is skipped, and the first of several
    duplicate candidates is inserted. With ``overwrite`` the responses of a
    cached site are replaced by the responses of the duplicate candidate, and
    the last of several duplicate candidates wins. The variable values of the
    cached site are kept.

    Args:
        candidates: Prepared sites (see :func:`_prepare_sites`).
        cache: Sites that are already in the cache.
        numeric_vars: Names of the float and int variable elements.
        cat_vars: Names of the categorical variables.
        response_names: Names of the response elements.
        delta: Distance below which two sites are the same.
        overwrite: Whether the responses of cached sites are replaced.

    Returns:
        A tuple ``(updates, new_rows)``. ``updates`` maps the position of a
        cached row to its new responses. ``new_rows`` are the rows to insert.
    """
    target = _match_sites(candidates, cache, numeric_vars, cat_vars, delta)
    if not overwrite:
        return {}, candidates.loc[target < 0]

    n_cached = len(cache)
    last_for_cached: Dict[int, int] = {}
    last_for_new: Dict[int, int] = {}
    for i, matched in enumerate(target):
        if matched < 0:
            last_for_new[i] = i
        elif matched < n_cached:
            last_for_cached[int(matched)] = i
        else:
            last_for_new[int(matched) - n_cached] = i

    updates = {
        position: candidates.iloc[i][list(response_names)]
        for position, i in last_for_cached.items()
    }
    new_rows = candidates.iloc[sorted(last_for_new)].copy()
    for k, i in last_for_new.items():
        if i != k:
            for name in response_names:
                new_rows.loc[k, name] = candidates.iloc[i][name]
    return updates, new_rows


def _na_positions(cache: pd.DataFrame, response_names: Sequence[str], how: str) -> np.ndarray:
    """Positions of the cached rows with missing responses.

    Args:
        cache: The cached sites.
        response_names: Names of the response elements.
        how: ``'any'`` for rows where at least one response is missing, ``'all'``
            for rows where all responses are missing.

    Returns:
        Integer array with the row positions in ``cache``.

    Raises:
        ValueError: If ``how`` is not ``'any'`` or ``'all'``.
    """
    _validate_how(how)
    missing = cache[list(response_names)].isna()
    rows = missing.any(axis=1) if how == "any" else missing.all(axis=1)
    return np.flatnonzero(rows.to_numpy())


# ----------------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------------
def _read_cache_table(
    connection: sqlite3.Connection, table_name: str, dtypes: Dict[str, object]
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Read the cache table and apply the cache dtypes.

    Args:
        connection: Open connection.
        table_name: Name of the cache table.
        dtypes: Cache dtype of each column, see :func:`_get_cache_dtypes`.

    Returns:
        A tuple ``(cache, rowids)``. ``cache`` has a RangeIndex. ``rowids`` has
        the SQLite ``rowid`` of each row in the same order, to find the row in
        the database again.
    """
    df = pd.read_sql(
        f"SELECT rowid AS {_quote(_ROWID_COLUMN)}, * FROM {_quote(table_name)} ORDER BY rowid",
        connection,
    )
    rowids = df.pop(_ROWID_COLUMN).to_numpy(dtype=np.int64)
    for col, dtype in dtypes.items():
        if isinstance(dtype, pd.CategoricalDtype):
            df[col] = pd.Categorical(
                df[col], categories=dtype.categories, ordered=dtype.ordered
            )
        else:
            df[col] = df[col].astype(dtype)
    return df, rowids


def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    """Return True if the table exists in the database.

    Args:
        connection: Open connection.
        table_name: Name of the cache table.

    Returns:
        True if the database has a table with this name.
    """
    row = connection.execute(
        "SELECT count(name) FROM sqlite_master WHERE type = 'table' AND name = ?;",
        (table_name,),
    ).fetchone()
    return row[0] > 0


def _check_table_columns(
    connection: sqlite3.Connection, table_name: str, columns: List[str]
) -> None:
    """Raise ``ValueError`` if the table columns differ from ``columns``.

    Args:
        connection: Open connection.
        table_name: Name of the cache table.
        columns: The expected column names, in order.

    Raises:
        ValueError: If the table name is invalid or the columns of the table
            are not ``columns``.
    """
    _validate_table_name(table_name)
    existing = [row[1] for row in connection.execute(f"PRAGMA table_info({_quote(table_name)})")]
    if existing != columns:
        raise ValueError(
            f"The columns of table '{table_name}' are different from the OptProblem. "
            f"Table: {existing}. OptProblem: {columns}."
        )


def _sql_values(rows: pd.DataFrame, columns: Sequence[str]) -> List[list]:
    """Rows as lists of plain Python values. Missing values become None.

    Args:
        rows: The rows to convert.
        columns: The columns to use, in order.

    Returns:
        One list with a value for each column for each row.
    """
    per_column = []
    for name in columns:
        values = rows[name].tolist()
        # sqlite3 cannot bind NumPy scalars such as numpy.int64
        per_column.append(
            [
                None
                if pd.isna(value)
                else (value.item() if isinstance(value, np.generic) else value)
                for value in values
            ]
        )
    return [list(row) for row in zip(*per_column)]


def _insert_rows(
    connection: sqlite3.Connection, table_name: str, rows: pd.DataFrame
) -> List[int]:
    """Append rows to the cache table without committing.

    Args:
        connection: Open connection.
        table_name: Name of the cache table.
        rows: The rows to append.

    Returns:
        The ``rowid`` of each new row, in the order of ``rows``.
    """
    if rows.empty:
        return []
    columns = list(rows.columns)
    sql = (
        f"INSERT INTO {_quote(table_name)} ({', '.join(_quote(c) for c in columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)})"
    )
    connection.executemany(sql, _sql_values(rows, columns))
    newest = connection.execute(
        f"SELECT rowid FROM {_quote(table_name)} ORDER BY rowid DESC LIMIT ?", (len(rows),)
    ).fetchall()
    return [row[0] for row in reversed(newest)]


def _append_new_rows(
    connection: sqlite3.Connection, table_name: str, rows: pd.DataFrame
) -> List[int]:
    """Append rows to the cache table and commit. Roll back on failure.

    Args:
        connection: Open connection.
        table_name: Name of the cache table.
        rows: The rows to append.

    Returns:
        The ``rowid`` of each new row, in the order of ``rows``.
    """
    try:
        rowids = _insert_rows(connection, table_name, rows)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return rowids


def _apply_changes(
    connection: sqlite3.Connection,
    table_name: str,
    rowids: np.ndarray,
    updates: Dict[int, pd.Series],
    new_rows: pd.DataFrame,
) -> List[int]:
    """Overwrite and insert rows in one transaction.

    Args:
        connection: Open connection.
        table_name: Name of the cache table.
        rowids: ``rowid`` of each cached row, by position.
        updates: New responses by position of the cached row.
        new_rows: Rows to insert.

    Returns:
        The ``rowid`` of each inserted row.
    """
    try:
        if updates:
            columns = list(next(iter(updates.values())).index)
            sql = (
                f"UPDATE {_quote(table_name)} SET "
                f"{', '.join(_quote(c) + ' = ?' for c in columns)} WHERE rowid = ?"
            )
            frame = pd.DataFrame(list(updates.values())).reset_index(drop=True)
            values = _sql_values(frame, columns)
            parameters = [
                row + [int(rowids[position])] for row, position in zip(values, updates)
            ]
            connection.executemany(sql, parameters)
        new_rowids = _insert_rows(connection, table_name, new_rows)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return new_rowids


def _delete_rows(
    connection: sqlite3.Connection, table_name: str, rowids: Sequence[int]
) -> None:
    """Delete rows by ``rowid`` in one transaction. Roll back on failure.

    Args:
        connection: Open connection.
        table_name: Name of the cache table.
        rowids: The ``rowid`` of each row to delete.
    """
    try:
        connection.executemany(
            f"DELETE FROM {_quote(table_name)} WHERE rowid = ?",
            [(int(rowid),) for rowid in rowids],
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise


# ----------------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------------
def add_sites_to_cache(
    sites: pd.DataFrame,
    opt_problem: OptProblem,
    db_name: str,
    table_name: str = "Design_Data",
    delta: float = 1e-8,
    overwrite: bool = False,
) -> int:
    """Add sites with known responses to the SQLite cache of an evaluator.

    Use this to fill the cache with sites from an earlier run. The sites do not
    need an evaluator. An evaluator that uses the same database and table
    returns the stored responses for these sites without evaluating them.

    All checks run before anything is written, so a failed check adds no rows.

    Args:
        sites: DataFrame with a column for every variable and every response of
            ``opt_problem``. An array variable has one column that holds an array
            in each row. Extra columns are ignored. The DataFrame is not
            changed. A response may be NaN, then the evaluator returns NaN for
            that site and does not evaluate it.
        opt_problem: Problem definition of the evaluator that uses the cache.
        db_name: Path of the SQLite database file. It is created if needed.
        table_name: Name of the table. Defaults to ``'Design_Data'``.
        delta: Unscaled distance used to determine if two sites are
            duplicate. A site is a duplicate if a cached site, or an earlier row
            of ``sites``, is closer than ``delta`` on the float and int variables
            and has equal categorical values. Defaults to 1e-8.
        overwrite: What to do with a duplicate site. When False (default) the
            duplicate is skipped and the first responses are kept. When True the
            responses of the cached site are replaced by the responses of the
            duplicate, and the last of several duplicates in ``sites`` wins. The
            variable values of the cached site are not changed.

    Returns:
        The number of rows that were written, which are the new rows and, with
        ``overwrite``, the rows with replaced responses.

    Raises:
        TypeError: If ``sites`` is not a DataFrame.
        ValueError: If a column is missing, a value cannot be converted to the
            type of its variable (non-integer in an int column, unknown
            category, non-numeric value), a variable is NaN, a variable or
            response is not of type float, int, categorical or an array of floats,
            the table name is invalid, or an existing table has different columns
            than the ``opt_problem``.
    """
    _validate_table_name(table_name)
    CacheOptions(table_name=table_name, delta=delta)  # checks the delta
    _check_supported_types(opt_problem)
    dtypes = _get_cache_dtypes(opt_problem)
    variable_names = _unrolled_names(opt_problem.variables)
    response_names = _unrolled_names(opt_problem.responses)
    cat_vars = [var.name for var in opt_problem.variables if var.class_type == "cat"]
    numeric_vars = [name for name in variable_names if name not in cat_vars]

    prepared = _prepare_sites(sites, opt_problem, dtypes)
    _check_variables_not_nan(prepared, variable_names)

    columns = list(dtypes)
    connection = sqlite3.connect(db_name)
    try:
        table_exists = _table_exists(connection, table_name)
        if table_exists:
            _check_table_columns(connection, table_name, columns)
            cache, rowids = _read_cache_table(connection, table_name, dtypes)
        else:
            cache = pd.DataFrame(
                {name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()}
            )
            rowids = np.empty(0, dtype=np.int64)

        updates, new_rows = _plan_changes(
            prepared, cache, numeric_vars, cat_vars, response_names, delta, overwrite
        )
        if not updates and new_rows.empty:
            return 0

        if not table_exists:
            cache.to_sql(table_name, connection, index=False)
        _apply_changes(connection, table_name, rowids, updates, new_rows)
        return len(updates) + len(new_rows)
    finally:
        connection.close()


def drop_na_sites_from_cache(
    opt_problem: OptProblem,
    db_name: str,
    how: str = "any",
    table_name: str = "Design_Data",
) -> int:
    """Delete sites with missing responses from the SQLite cache of an evaluator.

    A site with missing responses is returned as it is by an evaluator with the
    cache. Delete it, so that the site is evaluated again. Missing responses
    come from failed evaluations, or from sites that were added without
    responses.

    Args:
        opt_problem: Problem definition of the evaluator that uses the cache.
        db_name: Path of the SQLite database file.
        how: ``'any'`` (default) deletes a site if at least one response is
            missing. ``'all'`` deletes a site only if all responses are missing.
            An array response counts with all of its elements.
        table_name: Name of the table. Defaults to ``'Design_Data'``.

    Returns:
        The number of rows that were deleted. It is 0 if the table does not exist.

    Raises:
        ValueError: If ``how`` is not ``'any'`` or ``'all'``, the table name is
            invalid, or the table has different columns than the ``opt_problem``.
    """
    _validate_how(how)
    _validate_table_name(table_name)
    dtypes = _get_cache_dtypes(opt_problem)
    response_names = _unrolled_names(opt_problem.responses)

    connection = sqlite3.connect(db_name)
    try:
        if not _table_exists(connection, table_name):
            return 0
        _check_table_columns(connection, table_name, list(dtypes))
        cache, rowids = _read_cache_table(connection, table_name, dtypes)
        positions = _na_positions(cache, response_names, how)
        if len(positions) == 0:
            return 0
        _delete_rows(connection, table_name, rowids[positions])
        return len(positions)
    finally:
        connection.close()
