# Implementation Plan

Rules for all tasks:
- Run Python only as `.venv/Scripts/python.exe` (forward slashes, no approval prompt), for example `.venv/Scripts/python.exe -m pytest tests/<file> -v`.
- Use Conventional Commits. One commit for each of SE-1 to SE-7, made after the tests of that change pass. Run `git add` for specific files, then `git commit`, as separate commands.
- Work on the branch that GitLab created for the issue (`122-issues-found-during-use`). Do not create a local branch. Do not push to `dev` or `main`.
- Write the failing test first when the task fixes a defect.

- [x] 0. Preparation
  - [x] 0.1 Branch: `122-issues-found-during-use`.
  - [x] 0.2 Baseline: the existing suite had no failures before the changes.
  - [x] 0.3 Source of `check_opt_prob` received from the user in the chat.

## Wave 1: surrogate models

- [x] 1. SE-1: build the class of the caller (commit `b4b7999`)
- [x] 2. SE-2: hook for the `OptProblem` class (commit `6694c05`)

## Wave 2: docs

- [x] 3. SE-3: mermaid zoom setting
  - Installed `sphinxcontrib-mermaid` 2.1.1 (newest). It still registers `mermaid_d3_zoom` and has no `mermaid_zoom`, so `docs/source/conf.py` stays unchanged. `tests/test_sphinx_build.py` passes. No commit.

## Wave 3: cache

- [x] 4. SE-4: `cacher` and `names` (commit `d67b2ef`)
  - Both defects reproduced first. Defect 2 (categorical variables) was real.
- [x] 5. SE-5: add sites to the cache (commit `05cc04a`)

## Wave 4: fixed variables

- [x] 6. SE-6: one rule for fixed variables (commit `e36ded2`)
  - [x] 6.1 `CategoricalVariable` rejects repeated categories. No repeated categories exist in `src/`, `tests/`, `docs/`.
  - [x] 6.2 `fixed_mask` and `is_fixed` in `utilities/fixed_variables.py`, exported.
  - [x] 6.3 Fully fixed `ArrayVariable` in `Evaluator.__call__` reproduced ("Lengths must match") and fixed. Partly fixed arrays check only their fixed elements.
  - [x] 6.4 `get_opt_problem_constant_vars` uses `is_fixed`. Surrogate models do not support `ArrayVariable` at all (see Outcome notes), so the array cases are tested at the `get_opt_problem_constant_vars` level.
  - [x] 6.5 `OptProblem.build_maps` builds the `fixed` column from `fixed_mask`.
  - [x] 6.6 Release notes: no changelog file exists in the repository. The two behavior changes are in the commit message and go into the merge request description.

## Wave 5: utilities

- [x] 7. SE-7: move `check_opt_prob` (commit `7588997`)

## Wrap-up

- [x] 8. Final checks
  - [x] 8.1 Full suite (without `slow` and `integration` markers): 880 passed. `tests/test_sphinx_build.py` (slow, integration) passed.
  - [x] 8.2 Docs: new page `docs/source/reference/utilities.rst` for the new public functions. `cacher.add_sites` is picked up by the existing `decorators.rst`.
  - [ ] 8.3 Push the branch (no force) and open the merge request in GitLab, target `dev`.

## Outcome notes

Differences from the design, and findings for the maintainers:

1. **`fixed_mask` needs finite bounds.** Bounds `(inf, inf)` and NaN bounds are never fixed.
2. **Surrogate models did not support `ArrayVariable`.** Fixed in a follow-up commit (`119c3ac`). The models keep arrays in the DataFrame and work on the elements of the arrays: `nind`, `ndep`, `nonconstant_variables`, `flat_inputs`, `flat_outputs`. Fixed elements of a partly fixed array are constants.
3. **`Evaluator.evaluate_gradient` failed for array-valued input columns.** Fixed in a follow-up commit (`662737c`). `_compute_signature` falls back to hashing shape, dtype and bytes of the arrays.
4. **`ArrayVariable.serialize_bounds` checked the lower bound twice.** Fixed in a follow-up commit (`b05133e`). Uniform bounds are now stored as Python floats, because NumPy scalars could not be read back.
   Two related defects were found and fixed on the way: `Evaluator.__call__` wrote scalar NaN into array responses for sites that do not match the fixed values, and it raised a `KeyError` for `names` with fixed variables (`5781115`).
5. **`check_opt_prob` accepts comma indices.** SE names array elements `ra[1,2]`, so `_split_element_name` accepts `ra[1,2]` and `ra[1][2]`. An index outside of the shape, an array response without an index, and a categorical response in a constraint raise `ValueError`.
6. **Cache index.** `cacher.__call__` now resets the cache index after appending, because cached rows are looked up by label and the index could contain duplicates.
7. **`get_constant_vars`** (unused legacy function in `utilities/utility.py`) also uses the exact rule now.
8. **Hooks.** The two Python-environment hooks were removed, and the steering file `python-environment.md` is always included and states the forward-slash form.
