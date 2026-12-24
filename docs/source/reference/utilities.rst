Utilities
=========

Helper functions that work with an ``OptProblem`` and with the cache of an evaluator.

Adding sites to the cache
-------------------------

Use :func:`~standard_evaluator.utilities.add_sites_to_cache` to store sites with known
responses, for example from an earlier run, in the SQLite cache of an evaluator. When an
evaluator was created with the ``cache`` option, the method ``add_to_cache`` does the same
with the in-memory cache and the database of that evaluator.

.. autofunction:: standard_evaluator.utilities.add_sites_to_cache

Removing sites with missing responses
-------------------------------------

A site with missing responses is returned as it is by an evaluator with a cache. Use
:func:`~standard_evaluator.utilities.drop_na_sites_from_cache` to delete these sites, so that they
are evaluated again. An evaluator with a cache also has the method ``drop_na_from_cache``.

.. autofunction:: standard_evaluator.utilities.drop_na_sites_from_cache

Fixed variables
---------------

An element of a variable is fixed when its lower bound equals its upper bound exactly.
A categorical variable is fixed when it has exactly one allowed value. There is no
tolerance. A variable without bounds, such as a string variable, is never fixed by
these functions.

.. autofunction:: standard_evaluator.utilities.fixed_mask

.. autofunction:: standard_evaluator.utilities.is_fixed

Checking an optimization problem
--------------------------------

.. autofunction:: standard_evaluator.utilities.check_opt_prob
