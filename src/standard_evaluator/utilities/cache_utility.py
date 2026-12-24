"""Utilities to read from and add sites to the SQLite cache of an evaluator.

The cache stores one row for each evaluated site. A row holds the values of all
variables and all responses. The helpers in this module are shared by the
:class:`~standard_evaluator.evaluators.decorators.cache.cacher` decorator and by
:func:`add_sites_to_cache`, so that both use the same data types and the same
rule for duplicate sites.
"""

import re
import sqlite3
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from standard_evaluator.problem import OptProblem
from standard_evaluator.utilities.utility import concat_w_empty

_SUPPORTED_CLASS_TYPES = ("float", "int", "cat")
_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _get_cache_dtypes(opt_problem: OptProblem) -> Dict[str, object]:
    """Return the pandas dtype of each variable and response in the cache.

    Args:
        opt_problem: Problem definition.

    Returns:
        Dictionary with the variable and response names as keys. Categorical
        entries get an ordered ``CategoricalDtype``, integer entries ``Int64``
        and all other entries ``float64``.
    """
    dtypes: Dict[str, object] = {}
    for var in list(opt_problem.variables) + list(opt_problem.responses):
        if var.class_type == "cat":
            dtypes[var.name] = pd.CategoricalDtype(
                categories=var.bounds, ordered=True
            )
        elif var.class_type == "int":
            dtypes[var.name] = "Int64"
        else:
            dtypes[var.name] = "float64"
    return dtypes


def _check_supported_types(opt_problem: OptProblem) -> None:
    """Raise ``ValueError`` if a variable or response cannot be stored.

    Raises:
        ValueError: If the class type of a variable or response is not
            ``float``, ``int`` or ``cat`` (for example an array variable).
    """
    for var in list(opt_problem.variables) + list(opt_problem.responses):
        if var.class_type not in _SUPPORTED_CLASS_TYPES:
            raise ValueError(
                f"Cannot add sites to the cache: '{var.name}' has class_type "
                f"'{var.class_type}'. Only {list(_SUPPORTED_CLASS_TYPES)} are supported."
            )


def _validate_table_name(table_name: str) -> None:
    """Raise ``ValueError`` if the table name is not a plain SQL identifier."""
    if not isinstance(table_name, str) or not _TABLE_NAME_RE.match(table_name):
        raise ValueError(
            f"Invalid table name {table_name!r}. Use letters, digits and "
            "underscores, and do not start with a digit."
        )


def _convert_column(name: str, values: pd.Series, dtype: object) -> pd.Series:
    """Convert one column to the cache dtype and check the values.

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

    The input DataFrame is not changed.

    Raises:
        TypeError: If ``sites`` is not a DataFrame.
        ValueError: If a column is missing or a value cannot be converted.
    """
    if not isinstance(sites, pd.DataFrame):
        raise TypeError(
            f"sites must be a pandas DataFrame. Received a {type(sites).__name__} instead."
        )
    names = [var.name for var in opt_problem.variables] + [
        resp.name for resp in opt_problem.responses
    ]
    missing = [name for name in names if name not in sites.columns]
    if missing:
        raise ValueError(f"sites is missing required columns: {missing}")

    selected = sites[names].reset_index(drop=True)
    converted = {
        name: _convert_column(name, selected[name], dtypes[name]) for name in names
    }
    return pd.DataFrame(converted, columns=names)


def _check_variables_not_nan(sites: pd.DataFrame, variables: Sequence[str]) -> None:
    """Raise ``ValueError`` if a variable column has a missing value."""
    missing = sites[list(variables)].isna()
    if missing.any(axis=None):
        columns = [name for name in variables if missing[name].any()]
        raise ValueError(f"Variable columns must not contain NaN. Found NaN in: {columns}")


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
        known: Known sites with a column for each variable.
        site: One site with a value for every variable.
        numeric_vars: Names of the float and int variables.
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


def _find_new_sites(
    candidates: pd.DataFrame,
    cache: pd.DataFrame,
    numeric_vars: Sequence[str],
    cat_vars: Sequence[str],
    delta: float,
) -> np.ndarray:
    """Find the candidate sites that are not duplicates.

    A candidate is a duplicate if a cached site, or an earlier new candidate,
    has a squared distance less than ``delta**2`` on the float and int
    variables and equal categorical values. The first candidate is kept.

    Args:
        candidates: Prepared sites (see :func:`_prepare_sites`).
        cache: Sites that are already in the cache.
        numeric_vars: Names of the float and int variables.
        cat_vars: Names of the categorical variables.
        delta: Distance below which two sites are the same.

    Returns:
        Boolean array with one entry for each candidate. True means new.
    """
    variables = list(numeric_vars) + list(cat_vars)
    delta_sq = delta**2
    n_cached = len(cache)
    known = concat_w_empty([cache[variables], candidates[variables]]).reset_index(
        drop=True
    )
    active = np.zeros(len(known), dtype=bool)
    active[:n_cached] = True

    is_new = np.zeros(len(candidates), dtype=bool)
    for i in range(len(candidates)):
        position = n_cached + i
        if active.any():
            distances = squared_distances(
                known.loc[active], known.iloc[position], numeric_vars, cat_vars
            )
            if distances.min() < delta_sq:
                continue
        is_new[i] = True
        active[position] = True
    return is_new


def _read_cache_table(
    connection: sqlite3.Connection, table_name: str, dtypes: Dict[str, object]
) -> pd.DataFrame:
    """Read the cache table and apply the cache dtypes."""
    df = pd.read_sql(f"SELECT * FROM {table_name}", connection)
    for col, dtype in dtypes.items():
        if isinstance(dtype, pd.CategoricalDtype):
            df[col] = pd.Categorical(
                df[col], categories=dtype.categories, ordered=dtype.ordered
            )
        else:
            df[col] = df[col].astype(dtype)
    return df


def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    """Return True if the table exists in the database."""
    row = connection.execute(
        "SELECT count(name) FROM sqlite_master WHERE type = 'table' AND name = ?;",
        (table_name,),
    ).fetchone()
    return row[0] > 0


def _check_table_columns(
    connection: sqlite3.Connection, table_name: str, columns: List[str]
) -> None:
    """Raise ``ValueError`` if the table columns differ from ``columns``."""
    _validate_table_name(table_name)
    existing = [row[1] for row in connection.execute(f'PRAGMA table_info("{table_name}")')]
    if existing != columns:
        raise ValueError(
            f"The columns of table '{table_name}' are different from the OptProblem. "
            f"Table: {existing}. OptProblem: {columns}."
        )


def _append_new_rows(
    connection: sqlite3.Connection, table_name: str, rows: pd.DataFrame
) -> None:
    """Append rows to the cache table and commit. Roll back on failure."""
    try:
        rows.to_sql(table_name, connection, if_exists="append", index=False)
        connection.commit()
    except Exception:
        connection.rollback()
        raise


def add_sites_to_cache(
    sites: pd.DataFrame,
    opt_problem: OptProblem,
    db_name: str,
    table_name: str = "Design_Data",
    delta: float = 1e-8,
) -> int:
    """Add sites with known responses to the SQLite cache of an evaluator.

    Use this to fill the cache with sites from an earlier run. The sites do not
    need an evaluator. An evaluator that uses the same database and table
    returns the stored responses for these sites without evaluating them.

    All checks run before anything is written, so a failed check adds no rows.

    Args:
        sites: DataFrame with a column for every variable and every response of
            ``opt_problem``. Extra columns are ignored. The DataFrame is not
            changed. A response may be NaN, then the evaluator returns NaN for
            that site and does not evaluate it.
        opt_problem: Problem definition of the evaluator that uses the cache.
        db_name: Path of the SQLite database file. It is created if needed.
        table_name: Name of the table. Defaults to ``'Design_Data'``.
        delta: Unscaled distance used to determine if two sites are
            duplicate. A site is skipped if a cached site, or an earlier row of
            ``sites``, is closer than ``delta`` on the float and int variables
            and has equal categorical values. The first responses are kept.
            Defaults to 1e-8.

    Returns:
        The number of rows that were written.

    Raises:
        TypeError: If ``sites`` is not a DataFrame.
        ValueError: If a column is missing, a value cannot be converted to the
            type of its variable (non-integer in an int column, unknown
            category, non-numeric value), a variable is NaN, a variable or
            response is not of type float, int or categorical, the table name is
            invalid, or an existing table has different columns than the
            ``opt_problem``.
    """
    _validate_table_name(table_name)
    _check_supported_types(opt_problem)
    dtypes = _get_cache_dtypes(opt_problem)
    variables = [var.name for var in opt_problem.variables]
    cat_vars = [var.name for var in opt_problem.variables if var.class_type == "cat"]
    numeric_vars = [name for name in variables if name not in cat_vars]

    prepared = _prepare_sites(sites, opt_problem, dtypes)
    _check_variables_not_nan(prepared, variables)

    columns = list(dtypes)
    connection = sqlite3.connect(db_name)
    try:
        table_exists = _table_exists(connection, table_name)
        if table_exists:
            _check_table_columns(connection, table_name, columns)
            cache = _read_cache_table(connection, table_name, dtypes)
        else:
            cache = pd.DataFrame(
                {name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()}
            )

        is_new = _find_new_sites(prepared, cache, numeric_vars, cat_vars, delta)
        new_rows = prepared.loc[is_new]
        if new_rows.empty:
            return 0

        if not table_exists:
            cache.to_sql(table_name, connection, index=False)
        _append_new_rows(connection, table_name, new_rows)
        return len(new_rows)
    finally:
        connection.close()
