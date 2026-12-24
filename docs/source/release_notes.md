# Release Notes

The release notes of Standard Evaluator. They are generated from the
[GitHub releases](https://github.com/Boeing/standard-evaluator/releases) when the documentation is built.

<!-- unreleased:start -->
## Unreleased

### New

- Surrogate models support array variables as inputs and as responses. The models work on the
  elements of the arrays. `nind`, `ndep` and `nonconstant_variables` count elements, and the new
  properties `flat_inputs` and `flat_outputs` list their names, such as `arr[0,1]`. Fixed elements
  of a partly fixed array are constants of the model. The argument `names` selects responses by
  name, and an array response returns all of its elements. For models without arrays nothing changes.
- `add_sites_to_cache(sites, opt_problem, db_name)` adds sites with known responses to the SQLite
  cache of an evaluator. An evaluator with a cache also has `add_to_cache(sites)`. A site that is
  already in the cache is skipped. With `overwrite=True` its responses are replaced, and the last of
  several duplicates wins.
- `drop_na_sites_from_cache(opt_problem, db_name, how="any")` deletes sites with missing responses
  from the cache, so that they are evaluated again. `how="all"` only deletes sites where all
  responses are missing. An evaluator with a cache also has `drop_na_from_cache(how="any")`.
- `CacheOptions` is a Pydantic class for the `cache_options` argument of an evaluator, with the
  fields `table_name`, `delta` and `auto_update`. The values are checked when the options are
  created. A dictionary with the same keys is still accepted. There is a tutorial notebook about
  the cache in the new Tutorials section of the documentation.
- The cache works with array variables and array responses. They are stored unrolled, with a
  column for each element, named like `arr[0,1]`. Surrogate models with array variables can use a cache.
- `fixed_mask(variable)` and `is_fixed(variable)` give one rule for fixed variables in all of
  Standard Evaluator. `get_element_bounds(variable)` gives the bounds of each element of a variable.
- `check_opt_prob` is now in `standard_evaluator.utilities`.
- `SurrogateModel._opt_problem_class()` lets a model subclass use its own `OptProblem` subclass, so
  that extra fields survive `to_dict()` and `from_dict()`.
- `Evaluator.evaluate_gradient` works with array variables.
- The site log (`logging=True`) works with array variables and array responses. The log has its own
  copy of the arrays, and `get_log(unrolled=True)` returns a column for each element, named like
  `arr[0,1]`, which can be saved to a CSV file.

### Fixed

- `PolynomialModel.from_dict` and `get_response_models` return an object of the class of the caller.
- Changing an array after a call, or an array in the result of `get_log()`, no longer changes the
  site log. Before, the log kept references to the arrays.
- A surrogate model with a cache can be called with the `names` argument. The cache stores all
  responses of a site. Cached evaluators with categorical variables no longer fail.
- A fully fixed array variable no longer fails in `Evaluator.__call__`, and only the fixed
  elements of a partly fixed array are checked.
- Evaluators with array responses and fixed variables return NaN arrays for sites that do not match
  the fixed values. The `names` argument works with fixed variables.
- The bounds of an `ArrayVariable` survive `model_dump()`. Before, an upper bound was lost when all
  lower bounds were infinite, and uniform bounds could not be read back.
- `PolynomialModel.get_response_models` uses the order of the responses of the model, whatever the
  order of the names that are passed in.

### Changed

- The options of the cache are checked. An unknown option, a negative `delta`, or a `table_name`
  that is not a plain identifier (letters, digits and underscores, not starting with a digit) raises a
  `ValueError` when the evaluator is created. Before, an unknown option raised a `TypeError`, and the
  table name was not checked.
- `get_cache()` returns a column for each element of an array variable or response, such as
  `arr[0,1]`. Evaluators without arrays are not affected.
- A variable is fixed when its lower bound equals its upper bound **exactly**. Before, a tolerance of
  `1e-12` was used in some places. Bounds that differ by less than `1e-12` are now free.
- The categories of a `CategoricalVariable` must be unique. Repeated categories raise a `ValueError`.
  A categorical variable with a single category is now a fixed variable.
<!-- unreleased:end -->
