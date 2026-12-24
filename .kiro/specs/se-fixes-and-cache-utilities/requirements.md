# Requirements Document

## Introduction

This spec covers seven changes (SE-1 to SE-7) to `standard-evaluator`, checked against branch `117-remove-logo-for-now` on 2026-12-23. The changes fall into four groups:

- **Surrogate models (SE-1, SE-2):** `PolynomialModel` builds the base class instead of the caller's class. `to_dict()` followed by `from_dict()` loses the extra fields of `OptProblem` subclasses.
- **Docs (SE-3):** The Sphinx configuration uses a `sphinxcontrib-mermaid` setting name that newer releases no longer accept.
- **Evaluators and cache (SE-4, SE-5):** `cacher` rejects the `names` argument and may fail for categorical variables. Users have no supported way to add sites with known responses to the cache.
- **Utilities (SE-5, SE-6, SE-7):** One rule for fixed variables. `check_opt_prob` moves into `standard_evaluator.utilities`.

Implementation order: SE-1 before SE-2. SE-4 before or together with SE-5. SE-6 and SE-7 are independent. SE-3 is independent.

## Glossary

- **SE**: The `standard_evaluator` package.
- **OptProblem**: The Pydantic model in `standard_evaluator.problem` that defines variables, responses, objectives and constraints.
- **Evaluator**: The abstract base class in `evaluators/abstract_evaluator.py`.
- **SurrogateModel**: The base class in `surrogate_models/abstract_model.py`. It extends `Evaluator`.
- **PolynomialModel**: The model in `surrogate_models/polynomial_model.py`.
- **AbstractSmtModel**: The base class of the SMT-based models in `surrogate_models/smt_models/`.
- **cacher**: The SQLite-backed cache decorator in `evaluators/decorators/cache.py`.
- **Fixed element**: An element of a variable whose lower bound equals its upper bound exactly. A categorical variable is fixed when its list of allowed values has exactly one distinct value.
- **Fixed mask**: A flat boolean array with one entry for each element of a variable, in row-major order for array variables.
- **Mixin subclass**: A user subclass of `PolynomialModel` or an SMT model that adds behavior through a mixin or by overriding hooks.

## Requirements

### Requirement 1 (SE-1): `PolynomialModel` builds the class of the caller

**User Story:** As a developer who subclasses `PolynomialModel`, I want `from_dict()` and `get_response_models()` to return my subclass, so that behavior I add is not lost.

#### Acceptance Criteria

1. WHEN `_def_from_dict` of a `PolynomialModel` subclass builds a model, THE PolynomialModel SHALL construct it with `cls`.
2. WHEN `get_response_models` builds the projected model, THE PolynomialModel SHALL construct it with `type(self)`.
3. WHEN `from_dict()` is called on a subclass with the output of `to_dict()` of a subclass instance, THE returned object SHALL have exactly the type of the subclass.
4. WHEN `get_response_models()` is called on a subclass instance, THE returned object SHALL have exactly the type of the subclass.
5. THE return annotations of `_def_from_dict` and `get_response_models` SHALL remain `"PolynomialModel"`.
6. `AbstractSmtModel._def_from_dict` SHALL remain unchanged because it already builds the model with `cls`.
7. `SurrogateModel.from_dict` called on the base class SHALL keep dispatching to the direct subclasses of `SurrogateModel` and SHALL return the SE class.
8. THE test file `tests/surrogate_models/test_polynomial_model.py` SHALL contain tests that use the fixture `cantilever_beam_model` and a mixin subclass of `PolynomialModel` to check criteria 3 and 4. The constructor arguments and the argument of `get_response_models` SHALL be checked against the existing tests of that file.

### Requirement 2 (SE-2): Extra `OptProblem` fields survive `to_dict()` and `from_dict()`

**User Story:** As a developer whose model uses a subclass of `OptProblem` with extra fields, I want these fields to survive serialization, so that a restored model does not fall back to default values.

#### Acceptance Criteria

1. THE SurrogateModel SHALL provide the classmethod `_opt_problem_class()`. The default SHALL return the SE `OptProblem`.
2. THE `_def_from_dict` of PolynomialModel and of AbstractSmtModel SHALL validate the dictionary with `cls._opt_problem_class().model_validate(...)` and not with `OptProblem.model_validate(...)`.
3. WHEN a subclass overrides `_opt_problem_class()` and returns an `OptProblem` subclass with an extra field, THE field SHALL have the same value after `to_dict()` followed by `from_dict()`.
4. THE SE-2 change SHALL be implemented after SE-1, because the hook works only if the model is built with `cls`.
5. THE tests SHALL check that the default hook returns the SE `OptProblem`, and that an extra field survives the round trip. The tests SHALL cover `PolynomialModel` and one SMT model.
6. IF the SMT package is not installed, THEN the SMT test SHALL be skipped with `pytest.importorskip("smt")`.

### Requirement 3 (SE-3): Docs build with the newest `sphinxcontrib-mermaid`

**User Story:** As a maintainer, I want the docs to build with the newest `sphinxcontrib-mermaid`, so that the docs job does not fail on an unknown setting.

#### Acceptance Criteria

1. THE docs build SHALL be run with the newest `sphinxcontrib-mermaid` through `tests/test_sphinx_build.py`, using `.venv\Scripts\python.exe`.
2. IF the build reports `mermaid_d3_zoom` as an unknown setting, THEN `docs/source/conf.py` (section "Mermaid options") SHALL use `mermaid_zoom` with the same value.
3. IF the build does not report an unknown setting, THEN `conf.py` SHALL stay unchanged and the result SHALL be reported.
4. THE docs build SHALL finish without a Sphinx configuration warning about this setting.

### Requirement 4 (SE-4): `cacher` accepts `names` and handles categorical variables

**User Story:** As a user of a cached surrogate model, I want to call the model with or without `names`, so that caching does not make the call fail.

#### Acceptance Criteria

1. THE `cacher.__call__` SHALL have the signature `__call__(self, sites, **kwargs)`.
2. WHEN `names` is in `kwargs` (with any value, including `None`), THE cacher SHALL remove it and SHALL NOT pass it to the wrapped function.
3. WHEN a keyword argument other than `names` is given (for example `std_deviations`), THE cacher SHALL raise `TypeError`.
4. THE cacher SHALL always evaluate all responses of a site, so that the cache table never stores a partial row.
5. WHEN `cacher.__call__` returns, THE `sites` DataFrame SHALL have all responses, and `Evaluator.__call__` SHALL select the requested responses.
6. WHEN a cached surrogate model is called a second time with the same site, THE model SHALL NOT call `eval_np`.
7. THE `Evaluator.eval_list(sites, names)`, `SurrogateModel.eval_np` and `get_response_models` paths SHALL stay unchanged. `eval_np` SHALL NOT use the cache.
8. THE implementation SHALL first check whether a cached evaluator with a categorical variable fails in the distance computation `self._cache[self._variables] - sites.iloc[i][self._variables]`.
9. IF the check fails, THEN THE cacher SHALL compute the distance only for numeric variables and SHALL require equal values for categorical variables.
10. THE tests SHALL cover:
    - A cached surrogate model called with and without `names`, and a repeated site that does not call `eval_np`.
    - The same values through `eval_list(sites, names)` for a subset of the responses.
    - A cached evaluator with a categorical variable that returns the cached response for a repeated site.
    - A `TypeError` for an unknown keyword argument.

### Requirement 5 (SE-5): Add sites with known responses to the cache

**User Story:** As a user with known responses from an earlier run, I want to add them to the cache through a supported API, so that I do not write to the SQLite table by hand.

#### Acceptance Criteria

1. THE module `standard_evaluator/utilities/cache_utility.py` SHALL provide `add_sites_to_cache(sites, opt_problem, db_name, table_name="Design_Data", delta=1e-8) -> int`. THE function SHALL be exported from `standard_evaluator.utilities` and be in its `__all__`.
2. THE cacher SHALL provide `add_sites(sites) -> int`.
3. WHEN `cache` is set, THE Evaluator SHALL provide `evaluator.add_to_cache(sites)` as `self.add_to_cache = self._evaluate.add_sites`, next to `self.get_cache`. WHEN `cache` is not set, THE Evaluator SHALL NOT have the attribute `add_to_cache`.
4. IF the logging wrapper wraps the cacher, THEN both `get_cache` and `add_to_cache` SHALL find the cacher in the chain. This SHALL work when `cache` and `logging` are set together.
5. IF `sites` is not a `pandas.DataFrame`, THEN THE function SHALL raise `TypeError`.
6. IF a variable or response column is missing, THEN THE function SHALL raise `ValueError`. Extra columns SHALL be ignored. The input DataFrame SHALL NOT be changed.
7. THE function SHALL convert values to the dtypes of the cacher. IF an int column has a non-integer value, a categorical column has an unknown category, or a float column has a non-numeric value, THEN THE function SHALL raise `ValueError`.
8. IF a variable value is NaN, THEN THE function SHALL raise `ValueError`.
9. WHEN a response value is NaN, THE function SHALL write the row. THE evaluator SHALL then return NaN for that site and SHALL NOT evaluate it.
10. THE function SHALL skip a site if a cached site, or an earlier row in the same DataFrame, has a squared distance less than `delta**2` on float and int variables and equal categorical variables. THE first responses SHALL be kept.
11. IF a variable or response has a `class_type` other than `float`, `int` or `cat` (for example an array), THEN THE function SHALL raise `ValueError`.
12. IF the existing table has columns that differ from the `OptProblem`, THEN THE function SHALL raise `ValueError`.
13. THE function SHALL do all checks before it writes. A failed check SHALL write no rows.
14. THE function SHALL return the number of rows that it writes.
15. THE implementation SHALL move the dtype loop of `cacher.__init__` into `_get_cache_dtypes(opt_problem)` and SHALL add the helpers `_prepare_sites`, `_check_variables_not_nan` and `_find_new_sites`. THE cacher and the function SHALL use these helpers.
16. THE cacher SHALL keep `self._delta` in addition to `self._delta_sq`.
17. WHEN `cacher.add_sites` runs, IT SHALL read the database first if `auto_update` is on, SHALL use the in-memory `self._cache` for the duplicate check, and SHALL update `self._cache` after the write, so that the evaluator sees the new sites at once.
18. THE implementation SHALL be done after or together with Requirement 4.
19. THE tests SHALL cover:
    - `hasattr(evaluator, "add_to_cache")` is True only when `cache` is set.
    - After `evaluator.add_to_cache(df)`, `evaluator(df[variables])` evaluates no site and returns the cached responses.
    - `add_to_cache` with a logger and a cache together.
    - Duplicates, NaN responses, and each validation rule above.

### Requirement 6 (SE-6): One rule for fixed variables

**User Story:** As a user, I want one rule for fixed variables in all of SE, so that array and categorical variables behave in the same way everywhere.

#### Acceptance Criteria

1. THE package `standard_evaluator.utilities` SHALL provide `fixed_mask(variable)` and `is_fixed(variable)`, and SHALL list them in `__all__`.
2. THE `fixed_mask` SHALL return a flat boolean array with one entry for each element (row-major order for array variables). An element SHALL be fixed if `lb == ub` exactly.
3. WHEN a variable is categorical, `fixed_mask` SHALL treat it as fixed if its list of allowed values has exactly one value. Because of criterion 12, the list never has repeated values.
12. THE `CategoricalVariable.validate_bounds` validator in `problem.py` SHALL raise `ValueError` if `bounds` contains repeated values. Today it only rejects an empty list. The comparison SHALL use equality, because the values are of type `Any` and can be unhashable.
13. THE implementation SHALL search SE (source, tests, docs, notebooks, examples) for categorical variables with repeated values and SHALL fix them, so that the existing test suite passes.
14. THE release notes SHALL state two behavior changes: exact equality replaces the tolerance `1e-12`, and repeated categories are rejected.
4. WHEN a variable has no bounds, THE `fixed_mask` SHALL return not fixed. WHEN a bound is NaN, THE element SHALL be not fixed.
5. THE `is_fixed` SHALL return True if all elements are fixed.
6. THE `Evaluator.__call__` and `get_opt_problem_constant_vars` SHALL use `fixed_mask`. THE tolerance `1e-12` SHALL be removed.
7. THE construction of the free-variable maps in `problem.py` (`free_flat_var_positions`, `num_flat_vars`, `jac_row`) SHALL use `fixed_mask`, so that fixed entries of a partly fixed array are left out of the maps.
8. THE implementation SHALL confirm where `eval_np` and `eval_list` remove fixed variables, and SHALL use `fixed_mask` there.
9. WHEN `Evaluator.__call__` gets a fully fixed `ArrayVariable`, IT SHALL NOT fail with "Lengths must match".
10. WHEN a model has an array variable with no fixed entries, `get_opt_problem_constant_vars` SHALL NOT raise "truth value of an array is ambiguous".
11. THE tests SHALL cover:
    - `fixed_mask` for float, int, categorical (one value and several values) and array variables, with NaN bounds, and with a partly fixed array.
    - A model and an evaluator with a partly fixed array variable.
    - A model with an array variable that has no fixed entries.
    - A fully fixed array variable in `Evaluator.__call__`.
    - A `CategoricalVariable` with repeated values raises `ValueError`, including unhashable values.

### Requirement 7 (SE-7): `check_opt_prob` in `standard_evaluator.utilities`

**User Story:** As a user of SE, I want `check_opt_prob` in the public utilities, so that I can check the structure of an `OptProblem` without a private copy.

#### Acceptance Criteria

1. THE module `standard_evaluator/utilities/opt_problem_check.py` SHALL contain `check_opt_prob(opt_prob)` and its private helpers. THE name, the signature and the error types SHALL stay the same, so that callers need no change after the move.
2. THE function SHALL be exported from `standard_evaluator/utilities/__init__.py` and be in `__all__`.
3. IF the argument is not an SE `OptProblem`, THEN THE function SHALL raise `TypeError`. A subclass of `OptProblem` SHALL be accepted.
4. IF a variable or response name starts with `__`, THEN THE function SHALL raise `ValueError`.
5. IF the problem has no objective, THEN THE function SHALL raise `ValueError`.
6. IF an objective names an undefined variable or response, THEN THE function SHALL raise `ValueError`.
7. IF a constraint names an undefined response element, THEN THE function SHALL raise `ValueError`. An element of an array response SHALL use the flattened name, for example `ra[0]`.
8. IF the referenced response element has no finite lower or upper bound, THEN THE function SHALL raise `ValueError`.
9. THE module SHALL import `OptProblem` and `Variable` from `standard_evaluator.problem`. THE implementation SHALL check that this import does not cause a circular import, because `standard_evaluator.problem` imports from `standard_evaluator.utilities`.
10. THE tests SHALL be in `tests/utilities/test_opt_problem_check.py`. They SHALL cover each rule above, an array response with an element constraint, a wrong argument type, and an `OptProblem` subclass.

### Requirement 8: Cross-cutting rules

**User Story:** As a maintainer, I want these changes to follow the project conventions, so that they merge and release without rework.

#### Acceptance Criteria

1. ALL Python commands (tests, scripts, Sphinx) SHALL use `.venv\Scripts\python.exe`.
2. THE new tests SHALL be in `tests/` with names `test_*.py`. Tests that use optional packages SHALL use `pytest.importorskip`.
3. THE full existing test suite SHALL pass after each change, except for tests that need an unavailable external tool.
4. THE commits SHALL follow Conventional Commits. There SHALL be one commit for each of SE-1 to SE-7, made after the tests of that change pass. Scopes SHALL be, for example, `surrogate-models`, `evaluators`, `utilities`, `docs`.
5. THE work SHALL be done in one merge request on the branch that GitLab creates from one issue, and SHALL target `dev`. No local branches SHALL be created. The work SHALL be done in waves in this order: (1) SE-1, SE-2; (2) SE-3; (3) SE-4, SE-5; (4) SE-6; (5) SE-7. The commits are separate inside each wave.
6. WHEN the branch for the issue does not exist yet, THE work SHALL stop and ask the user to create it through GitLab.
7. THE public API changes (`add_to_cache`, `add_sites_to_cache`, `fixed_mask`, `is_fixed`, `check_opt_prob`, `_opt_problem_class`) SHALL be described in the docs where related functions are described.

## Decisions

1. **Delivery:** One merge request, done in waves, with one commit for each of SE-1 to SE-7 (Requirement 8).
2. **SE-6 tolerance:** Exact equality replaces the tolerance `1e-12`. This is accepted and goes in the release notes.
3. **SE-6 categoricals:** Categories must not repeat. `CategoricalVariable` currently allows repeated values, so a validator rejects them (Requirement 6, criteria 12 to 14).
4. **SE-5 `delta`:** An absolute distance in unscaled variable units, as in `cacher.__init__`.
5. **SE-7 old location:** `check_opt_prob` is moved from outside SE. SE needs no re-export.
