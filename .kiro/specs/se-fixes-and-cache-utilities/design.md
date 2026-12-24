# Design Document

## Overview

This design covers requirements SE-1 to SE-7 in `requirements.md`. It was written after reading the current source on branch `117-remove-logo-for-now`. Findings that differ from, or add to, the requirements are marked **Finding**.

Delivery: one merge request to `dev`, five waves, one commit for each of SE-1 to SE-7.

| Wave | Changes | Files |
|------|---------|-------|
| 1 | SE-1, SE-2 | `surrogate_models/polynomial_model.py`, `surrogate_models/abstract_model.py`, `surrogate_models/smt_models/abstract_smt_model.py` |
| 2 | SE-3 | `docs/source/conf.py` |
| 3 | SE-4, SE-5 | `evaluators/decorators/cache.py`, `evaluators/abstract_evaluator.py`, `utilities/cache_utility.py`, `utilities/__init__.py` |
| 4 | SE-6 | `utilities/fixed_variables.py` (new), `utilities/opt_problem_utility.py`, `evaluators/abstract_evaluator.py`, `problem.py`, `utilities/__init__.py` |
| 5 | SE-7 | `utilities/opt_problem_check.py` (new), `utilities/__init__.py` |

## SE-1 and SE-2: Subclass-safe model construction

### Current state (verified)

- `PolynomialModel.get_response_models` (line ~282) calls `PolynomialModel(...)`.
- `PolynomialModel._def_from_dict` (line ~412) calls `PolynomialModel(...)`, and validates with `OptProblem.model_validate` (line ~403).
- `AbstractSmtModel._def_from_dict` (line ~441) validates with `OptProblem.model_validate`. It already builds with `cls`.
- `SurrogateModel._def_from_dict` is an abstract classmethod at `abstract_model.py` line ~735.

### Design

1. In `polynomial_model.py`, replace `PolynomialModel(` with `cls(` in `_def_from_dict`, and with `type(self)(` in `get_response_models`.
2. Add to `SurrogateModel`:

```python
@classmethod
def _opt_problem_class(cls) -> type[OptProblem]:
    """Return the OptProblem class used to validate a stored opt_problem."""
    return OptProblem
```

3. Replace `OptProblem.model_validate(...)` with `cls._opt_problem_class().model_validate(...)` in the two `_def_from_dict` methods. The legacy `problem` key branch converts a dictionary to an `OptProblem` with the SE function. It stays unchanged, because the legacy format has no extra fields.

**Finding:** The test `Polynomial1DModel._def_from_dict` in `tests/surrogate_models/test_abstract_model.py` (line ~133) is a test double that calls `OptProblem.model_validate`. It needs no change.

### Test design

- `tests/surrogate_models/test_polynomial_model.py`: add the mixin subclass tests from the requirements. The existing tests build a model as `PolynomialModel(sites=..., options=PolynomialModelOptions(degree=...), opt_problem=...)`. The new tests use the same keyword arguments, with `PolynomialModelOptions(degree=...)` as needed. `get_response_models` takes `target_responses: List[str]`.
- Extra-field tests: define `class _ExtraOptProblem(OptProblem): note: str = "default"` and a model subclass that overrides `_opt_problem_class`. Set `note="x"`, round-trip, and assert `restored.opt_problem.note == "x"`. Check the exact attribute name of the `OptProblem` on the model before writing the test.
- SMT test: use one model (for example `IDWModel` or `LSModel`) with `pytest.importorskip("smt")`.

## SE-3: Docs build

Run `tests/test_sphinx_build.py` after `.venv\Scripts\python.exe -m pip install -U sphinxcontrib-mermaid`. If the build reports the unknown name, rename `mermaid_d3_zoom` to `mermaid_zoom` in `docs/source/conf.py`. If the build passes, leave `conf.py` unchanged and report it.

**Risk:** The `docs/` requirements may pin an older `sphinxcontrib-mermaid`. If so, a rename breaks the older version. In this case, check the pin and the `docs` extras in `pyproject.toml`, and raise the lower bound to the first version that supports `mermaid_zoom`.

## SE-4: `cacher` accepts `names`

### Current state (verified)

- `cacher.__call__(self, sites)` has no `names` or `**kwargs`.
- `Evaluator.__call__(sites, **kwargs)` passes `**kwargs` to `self._evaluate`. `SurrogateModel.__call__` always passes `names=names`.
- `site_logger.__call__(sites, **kwargs)` passes keyword arguments on. The order is Evaluator → site_logger → cacher → function.
- `Evaluator.eval_list` calls `self._evaluate(input_as_df)` without keyword arguments.

### Design

```python
def __call__(self, sites: pd.DataFrame, **kwargs) -> None:
    kwargs.pop("names", None)          # the cache always evaluates all responses
    if kwargs:
        raise TypeError(f"cacher got unexpected keyword arguments: {sorted(kwargs)}")
    ...                                # existing logic, the wrapped function gets no kwargs
```

`self._func(need_to_eval)` is called without keyword arguments. `SurrogateModel._evaluate` with no `names` writes `sites[self.outputs] = results`, which gives all responses.

**Finding (post-call check):** `Evaluator.__call__` checks `names` against `sites.columns` after `_evaluate`. After the cacher returns, `sites` has all responses (cached rows are filled by `sites.loc[point_cached, responses]`, other rows by the evaluation). The check passes.

**Finding (partial rows):** In the current code, `sites.loc[not_cached, self._responses] = need_to_eval.loc[:, self._responses]` needs all response columns in `need_to_eval`. This holds only when the wrapped function writes all responses. This is why `names` must not reach the function.

### Categorical distance (Defect 2)

The distance expression `self._cache[self._variables] - sites.iloc[i][self._variables]` subtracts DataFrame columns. For categorical dtype, pandas raises `TypeError`. Step 1 of the work is a failing test that reproduces this. The fix, if the test fails, is a helper:

```python
def _squared_distance(self, site_row) -> pd.Series:
    """Squared distance to all cached sites. inf where a categorical value differs."""
    dist = pd.Series(0.0, index=self._cache.index)
    for name in self._numeric_vars:
        dist += (self._cache[name].astype(float) - float(site_row[name])) ** 2
    for name in self._cat_vars:
        dist[self._cache[name].astype(object) != site_row[name]] = np.inf
    return dist
```

`self._numeric_vars` and `self._cat_vars` are computed once in `__init__` from `class_type`. The helper is shared by `__call__` and `_find_new_sites` (SE-5). Int columns have dtype `Int64`, so `.astype(float)` is used for them. A `pd.NA` in an Int64 variable column is not allowed (SE-5 criterion 8).

## SE-5: Add sites to the cache

### Module layout

`utilities/cache_utility.py` holds the shared helpers and the public function. `evaluators/decorators/cache.py` imports from it. `cache_utility.py` imports only `OptProblem` and pandas, so no circular import arises (`cache.py` already imports from `standard_evaluator.utilities`).

| Function | Purpose |
|----------|---------|
| `_get_cache_dtypes(opt_problem) -> dict` | The dtype loop that is now in `cacher.__init__`. `cat` gives an ordered `CategoricalDtype`, `int` gives `Int64`, `float` gives `float64`. Raises `ValueError` for any other `class_type`. |
| `_prepare_sites(sites, opt_problem, dtypes) -> pd.DataFrame` | Checks type and columns, copies only the variable and response columns, converts dtypes with strict checks (see below). |
| `_check_variables_not_nan(df, variables)` | Raises `ValueError` for NaN in a variable column. |
| `_find_new_sites(candidate, cache, variables, delta) -> np.ndarray` | Boolean mask over `candidate`. A row is new if it is not within `delta` of a cached row, or of an earlier kept row of `candidate`. Uses the same squared-distance rule as the cacher. |
| `add_sites_to_cache(sites, opt_problem, db_name, table_name, delta) -> int` | Public function. Opens the database, runs the checks, writes, and returns the count. |

### Strict conversion in `_prepare_sites`

- `float`: `pd.to_numeric(col, errors="raise")` then `float64`. A failure becomes `ValueError`.
- `int`: convert with `pd.to_numeric`, then check `(values == values.round())` for non-NaN values. A non-integer value raises `ValueError`. Then `Int64`. A response of type `int` may be NaN (`pd.NA`).
- `cat`: values not in `dtype.categories` raise `ValueError`. (`pd.Categorical` would silently give NaN.)
- The input DataFrame is never changed (`sites[cols].copy()`).

### Database handling

`add_sites_to_cache` and `cacher.add_sites` share one internal routine `_append_new_rows(connection, table_name, new_rows)`, which calls `to_sql(..., if_exists="append", index=False)` and commits. All checks run before this call (atomicity).

Existing-table check: read the column names with `PRAGMA table_info(<table>)`, compare them as a list to `variables + responses`, and raise `ValueError` on a difference. The table name is validated as an SQL identifier (letters, digits, underscore), because SQLite does not allow a bound parameter for a table name. **Finding:** the existing `cacher` interpolates `table_name` into SQL without validation. The new code validates it. The existing `cacher` code is not changed for this (YAGNI), but a note is added to the task list for the maintainers.

For a missing table, the function creates it from an empty DataFrame with the dtypes (the same as `cacher.__init__`).

`add_sites_to_cache` reads the existing cache from the database with the same dtype conversion as `cacher._read_db`. Move the conversion into a shared helper `_read_cache_table(connection, table_name, dtypes)` so that both paths use one implementation.

### `cacher` changes

- `__init__`: use `_get_cache_dtypes`, store `self._delta = delta` and `self._delta_sq = delta**2`.
- `add_sites(self, sites) -> int`: if `auto_update`, call `self._read_db()`. Then `_prepare_sites`, `_check_variables_not_nan`, `_find_new_sites(candidate, self._cache, ...)`, write the new rows, `self._cache = concat_w_empty([self._cache, new_rows])`, return `len(new_rows)`.
- A candidate that is a duplicate within the same DataFrame keeps the first row (the order of the DataFrame).

### Evaluator wiring

In `Evaluator.__init__`, directly after `self.get_cache = self._evaluate.get_cache`, add `self.add_to_cache = self._evaluate.add_sites`.

**Finding:** The logger wraps the cacher after these two lines run. The two attributes are bound methods of the cacher object, so they stay correct when the logger wraps it. No search through a wrapper chain is needed. A test with `cache` and `logging` set together confirms this. Also update the docstring of the `cache` parameter (it documents `get_cache`) to mention `add_to_cache`.

### Test design

New file `tests/utilities/test_cache_utility.py` for the function and the helpers. New file `tests/evaluators/test_cache_add_sites.py` for the evaluator wiring. Use `tmp_path` for the database files. Existing cache tests are extended in their own file for SE-4 (find them with a search for `cacher` in `tests/`).

## SE-6: One rule for fixed variables

### Current state (verified)

| Place | Rule |
|-------|------|
| `Evaluator.__call__` (`abstract_evaluator.py` line ~328) | `var.bounds is not None and np.array_equal(var.bounds[0], var.bounds[1])`, then `mask &= sites[var.name] == var.bounds[0]` |
| `get_opt_problem_constant_vars` | Categorical: `len(set(var.bounds)) == 1`. Others: `abs(ub - lb) <= 1e-12` |
| `OptProblem.build_maps` (`problem.py` line ~1030) | `var.bounds is None` gives fixed. Otherwise `np.array_equal(var.bounds[0], var.bounds[1])`, one value for all elements of the variable |
| `SurrogateModel.remove_constants`, `nonconstant_variables`, `nind` | Use `get_opt_problem_constant_vars` |
| `Evaluator.eval_np`, `eval_list` | Do not remove fixed variables. They call `self._evaluate`, and the fixed check is in `Evaluator.__call__` |

**Finding 1 (requirement 6.4 answered):** `Evaluator.eval_np` and `eval_list` do not remove fixed variables. The reduced space exists only in `SurrogateModel` (`remove_constants`, `nonconstant_variables`, `nind`), and these use `get_opt_problem_constant_vars`. So `fixed_mask` is needed in `get_opt_problem_constant_vars`, `Evaluator.__call__` and `build_maps`.

**Finding 2 (conflict with requirement 6.4):** `build_maps` treats a variable with `bounds is None` (a `StringVariable`) as always fixed, because the optimizer cannot perturb it. The requirement says `fixed_mask` returns "not fixed" for a variable without bounds. Both rules must hold. Decision: `fixed_mask` keeps its rule (no bounds means not fixed), and `build_maps` combines them: `fixed = fixed_mask(var) if var.bounds is not None else all True`. The `Evaluator.__call__` check keeps skipping variables without bounds, as today.

**Finding 3 (surrogate models and array variables):** `get_opt_problem_constant_vars` returns a dict keyed by variable index with a `(name, value)` tuple. It cannot describe a partly fixed array. Decision: for an `ArrayVariable`, the variable is constant only if `is_fixed(var)`, and the value is `var.bounds[0]` (an array). A partly fixed array stays a non-constant variable of the model. Whether a surrogate model supports `ArrayVariable` at all (the code uses `dataframe_to_float_ndarray` on variable columns) is checked in task 6.4. If the model does not support array variables, the test for "a model with an array variable that has no fixed entries" asserts the actual supported behavior, and the requirement is reported to the user.

### `fixed_mask` and `is_fixed`

New module `utilities/fixed_variables.py`:

```python
def fixed_mask(variable) -> np.ndarray:
    """Flat boolean array, one entry for each element. Exact lb == ub."""
    if variable.class_type == "cat":
        return np.array([len(variable.bounds) == 1], dtype=bool)
    if variable.bounds is None:
        n = int(np.prod(variable.shape)) if getattr(variable, "shape", None) else 1
        return np.zeros(n, dtype=bool)
    lb = np.asarray(variable.bounds[0], dtype=float)
    ub = np.asarray(variable.bounds[1], dtype=float)
    lb, ub = np.broadcast_arrays(lb, ub)
    # NaN compares False, so NaN bounds are never fixed
    mask = (lb == ub)
    # for an array variable with scalar bounds, broadcast to the variable shape
    ...
    return mask.ravel()


def is_fixed(variable) -> bool:
    mask = fixed_mask(variable)
    return bool(mask.size > 0 and mask.all())
```

Details to settle during implementation, against `ArrayVariable`: bounds can be a scalar or an array, and the number of elements comes from `variable.shape`. The mask length must equal `prod(shape)`; broadcast the bounds to `shape` first. Categorical: `len(bounds) == 1` is enough, because the new validator (Requirement 6, criterion 12) rejects repeated values.

**Infinite bounds:** `-inf == -inf` is True in NumPy, so a variable with bounds `(-inf, -inf)` would be fixed. Such bounds are invalid for a real variable, and `FloatVariable` should reject them. Decision: the mask requires finite bounds (`np.isfinite(lb) & (lb == ub)`). This is stricter than the requirement text and is added to the tests. Raise this with the user in the summary.

### Changes by place

1. `Evaluator.__call__`: for each variable, compute `mask_v = fixed_mask(var)`.
   - **Scalar variable (float, int, cat):** unchanged behavior with the new rule. Compare `sites[var.name] == var.bounds[0]`. For a categorical variable that is fixed, `bounds[0]` is the only value.
   - **Array variable:** the column holds one NumPy array per row. For a partly fixed array, compare only the fixed elements: `np.stack(sites[name])` reshaped to `(n_rows, n_elements)`, then `(values[:, mask_v] == lb_flat[mask_v]).all(axis=1)`. The row mask is the AND of these.
   - **Fully fixed array (known failure, "Lengths must match"):** the current code runs `sites[var.name] == var.bounds[0]` with an array on the right side, and pandas compares a Series of arrays with an array of a different length. The element-wise comparison above replaces it. A test reproduces the failure first.
   - A partly fixed array variable no longer makes the evaluator "fixed" for the whole variable. Rows whose fixed elements differ from the bounds get NaN responses, as for scalar variables.
2. `get_opt_problem_constant_vars`: use `is_fixed` and remove the tolerance. Categorical: `len(var.bounds) == 1` (through `is_fixed`). The value is `var.bounds[0]`, which for a float or int variable is the lower bound, as today. For arrays see Finding 3.
3. `build_maps`: build the `fixed` column from `fixed_mask(var)` for each variable (one entry for each flattened element, in row-major order, which matches `flatten_items_to_arrays`). Variables without bounds give all True (Finding 2). `_setup_partials` already derives `_free_flat_var_mask`, `_free_flat_var_positions`, `_num_flat_vars` and `_full_to_free_var_index` from the `fixed` column. So `free_flat_var_positions`, `num_flat_vars` and `jac_row` are correct once `fixed` is correct. No change in `_setup_partials` is needed. Verify with a test on a partly fixed array.
4. The finite-difference code (`_get_partials_by_central_difference`) perturbs only `free_flat_positions`, so it handles a partly fixed array once the map is right.

### `CategoricalVariable` validator

`validate_bounds` in `problem.py` (line ~340) adds a check after the empty check. The values are `Any` and can be unhashable, so use equality:

```python
for i, value in enumerate(var):
    if any(value == other for other in var[:i]):
        raise ValueError(f"Categories must be unique, but {value!r} is repeated")
```

Compare with care for NumPy values (use `bool(value == other)`, and catch `ValueError` from array comparison by treating it as "not equal"). After the change, search `src/`, `tests/`, `docs/` and the examples for categorical variables with repeated values (for example a categorical built to be "constant" with `["a", "a"]`) and fix them. `tests/` that test the old constant rule `len(set(bounds)) == 1` are updated to `len(bounds) == 1`.

### Release notes

Find the changelog or release-notes file (search for `CHANGELOG`, `release`, and `docs/source`). Add two entries: exact equality replaces `1e-12`, and repeated categories are rejected. If the project has no such file, the entry goes into the merge request description and the user is told.

## SE-7: `check_opt_prob`

**Finding:** `check_opt_prob` does not exist in this repository (a search of `*.py` found no match). The source has to come from the user (the function is moved from another project). The task is blocked until the user provides the source code of `check_opt_prob` and its helpers, or its location. In the meantime the design is:

- New module `utilities/opt_problem_check.py` with `check_opt_prob(opt_prob)` and private helpers.
- Imports: `from standard_evaluator.problem import OptProblem, Variable` at module level. `standard_evaluator.problem` imports from `standard_evaluator.utilities`, and `utilities/__init__.py` would import `opt_problem_check`, which imports `problem`. This is a cycle if `problem` is imported first. `opt_problem_utility.py` already imports `OptProblem` from `standard_evaluator.problem` at module level and is imported in `utilities/__init__.py`, so the same pattern already works. It works because `problem.py` imports the names it needs (`flatten_items_to_arrays` and others) from submodules such as `standard_evaluator.utilities.mapping`, and these are defined before `opt_problem_utility` in `utilities/__init__.py`. Keep the new import line after the `mapping` import and next to the `opt_problem_utility` import. A test that imports `standard_evaluator.problem` first, and `standard_evaluator.utilities` first, in a fresh interpreter, confirms there is no cycle.
- Rules as in the requirements. For a constraint on an array response element (`ra[0]`), use `res_element_to_string` and `flat_element_list` from `utilities/mapping.py` to build the allowed element names, so that the check shares the naming rule with `build_maps`.

## Error handling summary

| Case | Error |
|------|-------|
| Unknown keyword argument to `cacher.__call__` | `TypeError` |
| `add_sites` input not a DataFrame | `TypeError` |
| Missing column, bad value, NaN variable, unsupported type, table mismatch | `ValueError` |
| Repeated categories in `CategoricalVariable` | `ValueError` (pydantic `ValidationError`, which is a `ValueError` subclass) |
| `check_opt_prob` argument not an `OptProblem` | `TypeError` |
| `check_opt_prob` rule violation | `ValueError` |

## Testing strategy

- Each change starts with a failing test that reproduces the defect (SE-1, SE-4 both defects, SE-6 array cases).
- Commands: `.venv\Scripts\python.exe -m pytest tests/<file> -v`. Run the full suite `.venv\Scripts\python.exe -m pytest tests/` before the merge request, and `-m "not slow"` during the waves.
- Tests use `tmp_path` for SQLite files and `pytest.importorskip("smt")` for SMT models.
- Hypothesis is available for property tests. One property test is added for `fixed_mask` (the mask equals `lb == ub` element-wise for random finite bounds).

## Risks and open items

1. **SE-7 source is missing.** The user must provide `check_opt_prob`.
2. **Finite-bound rule in `fixed_mask`** is stricter than the requirement text (bounds `(inf, inf)` are not fixed).
3. **Surrogate models and array variables** may not be supported. Task 6.4 checks this.
4. **SE-3** may need a version bound in the docs dependencies.
5. **Repeated categories** may exist in docs notebooks and examples, which the search in task 6.1 finds.
