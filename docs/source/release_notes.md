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
  cache of an evaluator. An evaluator with a cache also has `add_to_cache(sites)`.
- `fixed_mask(variable)` and `is_fixed(variable)` give one rule for fixed variables in all of
  Standard Evaluator. `get_element_bounds(variable)` gives the bounds of each element of a variable.
- `check_opt_prob` is now in `standard_evaluator.utilities`.
- `SurrogateModel._opt_problem_class()` lets a model subclass use its own `OptProblem` subclass, so
  that extra fields survive `to_dict()` and `from_dict()`.
- `Evaluator.evaluate_gradient` works with array variables.

### Fixed

- `PolynomialModel.from_dict` and `get_response_models` return an object of the class of the caller.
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

- A variable is fixed when its lower bound equals its upper bound **exactly**. Before, a tolerance of
  `1e-12` was used in some places. Bounds that differ by less than `1e-12` are now free.
- The categories of a `CategoricalVariable` must be unique. Repeated categories raise a `ValueError`.
  A categorical variable with a single category is now a fixed variable.
<!-- unreleased:end -->
