"""
Created Aug. 31, 2022

@author Mikel Woo
"""

from abc import abstractmethod
from typing import List, Union, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from importlib.metadata import version
from numpy.typing import NDArray
from pydantic import BaseModel

from standard_evaluator.evaluators import NumpyEvaluator
from standard_evaluator.utilities import (
    apply_types_from_evaluator_info,
    remove_duplicates,
    get_opt_problem_constant_vars,
    fixed_mask,
    CacheOptions,
    generate_names,
    unroll_names_using_variables,
    unroll_data_frame_using_variables,
    roll_data_frame_using_variables,
)
from standard_evaluator.problem import ArrayVariable, OptProblem
from standard_evaluator.evaluator import EvaluatorInfo


def _legacy_problem_dict_to_opt_problem(problem_dict: dict) -> OptProblem:
    """Convert a legacy problem dictionary to an OptProblem.

    This is used only for deserializing old saved models. It is not part of
    the public API and should not be used for new code.

    Args:
        problem_dict: A legacy problem dict with structure like:
            {"variables": {"x": {"type": "float", "bounds": [...], ...}},
             "responses": {"y": {"type": "float", ...}}, ...}

    Returns:
        An OptProblem instance.
    """
    TYPE_MAPPING = {
        "float": "float",
        "int": "int",
        float: "float",
        int: "int",
        "categorical": "cat",
    }
    FIELDS = ["default", "shift", "scale"]
    full_dict = {"name": "legacy_problem"}
    for local_type in ["variables", "responses"]:
        local_info = []
        for local_name, info in problem_dict[local_type].items():
            local_dict = {"name": local_name}
            for field in FIELDS:
                if field in info:
                    local_value = info[field]
                    if isinstance(local_value, dict):
                        if local_value["use"]:
                            local_dict[field] = local_value["value"]
                    else:
                        local_dict[field] = info[field]
            if "type" in info:
                local_dict["class_type"] = TYPE_MAPPING[info["type"]]
            else:
                local_dict["class_type"] = "float"
            if local_dict["class_type"] == "cat":
                local_dict["bounds"] = info["bounds"]
            else:
                if "bounds" in info:
                    local_dict["bounds"] = tuple(info["bounds"])
            local_info.append(local_dict)
        full_dict[local_type] = local_info
    if "objectives" in problem_dict:
        full_dict["objectives"] = problem_dict["objectives"]
    if "constraints" in problem_dict:
        full_dict["constraints"] = problem_dict["constraints"]
    return OptProblem.model_validate(full_dict)


class SurrogateModel(NumpyEvaluator):
    """Defines behavior common to all surrogate models and what behaviors
    should be defined by the models themselves."""

    # ==================
    # |   Properties   |
    # ==================

    @property
    def constant_variables(self) -> Dict[int, Tuple[str, float]]:
        """The variables that are fixed in all of their elements and their values.

        A partly fixed array variable is not listed here. Its fixed elements are
        constants of the model as well, see :attr:`nonconstant_variables`.

        Returns:
            Dict[int, Tuple[str, float]]: A dict with constant variable indices
                as keys and (name, value) tuples as values.
        """
        return get_opt_problem_constant_vars(self._opt_problem)

    @property
    def flat_inputs(self) -> List[str]:
        """Names of all input elements. Array variables are unrolled.

        An element of an array variable is named like ``'arr[0,1]'``. Scalar
        variables keep their name.

        Returns:
            List[str]: The unrolled names of all inputs, in order.
        """
        return unroll_names_using_variables(list(self._opt_problem.variables))

    @property
    def flat_outputs(self) -> List[str]:
        """Names of all output elements. Array responses are unrolled.

        The columns of the arrays that the model works with (for example the
        output of ``eval_np``) are in this order.

        Returns:
            List[str]: The unrolled names of all outputs, in order.
        """
        return unroll_names_using_variables(list(self._opt_problem.responses))

    @property
    def nonconstant_variables(self) -> List[str]:
        """The names of the non-constant input elements.

        An element is constant if its lower bound equals its upper bound. Array
        variables are unrolled, so a partly fixed array contributes the names
        of its free elements.

        Returns:
            List[str]: A list of the non-constant input elements, in order.
        """
        constant_names = self._flat_constants()
        return [name for name in self.flat_inputs if name not in constant_names]

    @property
    def nind(self) -> int:
        """The number of nonconstant input elements.

        Returns:
            int: Count of nonconstant input elements. This is the number of
                columns of the input arrays of the model.
        """
        return len(self.nonconstant_variables)

    @property
    def ndep(self) -> int:
        """The number of output elements.

        Returns:
            int: Count of output elements. Array responses count with all of
                their elements. This is the number of columns that the model
                returns.
        """
        return len(self.flat_outputs)

    def _flat_constants(self) -> Dict[str, float]:
        """Names and values of all constant input elements, including the
        fixed elements of partly fixed array variables.

        Returns:
            Dict[str, float]: Maps the name of each constant element to its value.
                The names of array elements are like ``'arr[0,1]'``.
        """
        constants: Dict[str, float] = {}
        for var in self._opt_problem.variables:
            element_mask = fixed_mask(var)
            if not element_mask.any():
                continue
            if isinstance(var, ArrayVariable):
                names = generate_names(var.name, var.shape)
                values = np.broadcast_to(
                    np.asarray(var.bounds[0], dtype=float), var.shape
                ).ravel()
                for name, is_constant, value in zip(names, element_mask, values):
                    if is_constant:
                        constants[name] = float(value)
            else:
                constants[var.name] = var.bounds[0]
        return constants

    def _has_array_variables(self) -> bool:
        """True if an input or response is an array variable.

        Returns:
            bool: True if at least one variable or response is an array variable.
        """
        return any(
            isinstance(var, ArrayVariable)
            for var in list(self._opt_problem.variables)
            + list(self._opt_problem.responses)
        )

    def _flat_frame(self, sites: pd.DataFrame, variables: list) -> pd.DataFrame:
        """DataFrame with one column for each element of the variables.

        Only the variables that are columns of ``sites`` are used. Without
        array variables the columns already are the elements, so ``sites``
        is returned as is.

        Args:
            sites: DataFrame with array valued cells for array variables.
            variables: The variables to unroll.

        Returns:
            pd.DataFrame: The unrolled DataFrame.
        """
        present = [var for var in variables if var.name in sites.columns]
        if not any(isinstance(var, ArrayVariable) for var in present):
            return sites
        return unroll_data_frame_using_variables(sites, present)

    @property
    def _flat_sites(self) -> pd.DataFrame:
        """The calibration sites with one column for each input and output element.

        Cached; invalidated when ``self._sites`` is reassigned.

        Returns:
            pd.DataFrame: The sites with a column for each element of the
                variables and responses.
        """
        if self._flat_sites_cache is None:
            self._flat_sites_cache = self._flat_frame(
                self._sites,
                list(self._opt_problem.variables) + list(self._opt_problem.responses),
            )
        return self._flat_sites_cache

    def _prepare_sites(self, sites: pd.DataFrame) -> pd.DataFrame:
        """Bring sites into the form that the model stores.

        The model stores array variables as one column that holds an array in
        each row. This method also accepts the unrolled form with a column for
        each element, for example ``'arr[0]'``. In addition, it accepts only
        the non-constant elements, as stored by ``to_dict`` for SMT models.
        The constant elements are added.

        Args:
            sites: Sites in any of these forms.

        Returns:
            pd.DataFrame: Sites with one column for each variable and response,
                or ``sites`` if it is not in one of the forms.
        """
        if not isinstance(sites, pd.DataFrame):
            return sites
        columns = set(sites.columns)
        if set(self.inputs + self.outputs) <= columns:
            return sites

        variables = list(self._opt_problem.variables) + list(
            self._opt_problem.responses
        )
        all_elements = self.flat_inputs + self.flat_outputs
        if set(all_elements) <= columns:
            return roll_data_frame_using_variables(sites[all_elements], variables)

        free_elements = self.nonconstant_variables + self.flat_outputs
        if set(free_elements) <= columns:
            flat = sites[free_elements].copy()
            for name, value in self._flat_constants().items():
                flat[name] = value
            return roll_data_frame_using_variables(flat[all_elements], variables)
        return sites

    def _remove_duplicate_sites(self, sites: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicated sites. See :func:`remove_duplicates`.

        Duplicates are found with the elements of array variables.

        Args:
            sites: Sites with a column for each variable and response.

        Returns:
            pd.DataFrame: The sites without duplicates, in the form of ``sites``.
        """
        if not self._has_array_variables():
            return remove_duplicates(sites, self.inputs, self.outputs)
        variables = list(self._opt_problem.variables) + list(
            self._opt_problem.responses
        )
        flat = self._flat_frame(sites, variables)
        kept = remove_duplicates(flat, self.flat_inputs, self.flat_outputs)
        return sites.iloc[kept.index.to_numpy()]

    @property
    def xlb(self) -> NDArray[np.float64]:
        """The lower left corner of the box that bounds the input sites.

        Cached; invalidated when ``self._sites`` is reassigned.

        Returns:
            NDArray[np.float64]: An array of length nind containing the lower
                left corner of the bounding box.
        """
        if self._xlb_cache is None:
            self._xlb_cache = np.min(self.sites_input, axis=0)
        return self._xlb_cache

    @property
    def xub(self) -> NDArray[np.float64]:
        """The upper right corner of the box that bounds the input sites.

        Cached; invalidated when ``self._sites`` is reassigned.

        Returns:
            NDArray[np.float64]: An array of length nind containing the upper
                right corner of the bounding box.
        """
        if self._xub_cache is None:
            self._xub_cache = np.max(self.sites_input, axis=0)
        return self._xub_cache

    @property
    def _sites(self) -> pd.DataFrame:
        """The calibration sites (backing store for :attr:`sites`).

        Reassigning this attribute invalidates the derived caches
        (``sites_input``, ``xlb``, ``xub``) via the setter. Since every site
        mutation reassigns it, those caches cannot go stale.

        Returns:
            pd.DataFrame: The calibration sites.
        """
        return self._sites_df

    @_sites.setter
    def _sites(self, value: pd.DataFrame) -> None:
        self._sites_df = value
        self._invalidate_site_caches()

    def _invalidate_site_caches(self) -> None:
        """Clear cached quantities derived from the calibration sites."""
        self._sites_input_cache = None
        self._flat_sites_cache = None
        self._xlb_cache = None
        self._xub_cache = None

    @property
    def sites(self) -> pd.DataFrame:
        """Sites currently used to calibrate the model.

        Returns:
            pd.DataFrame: The calibration sites.
        """
        return self._sites

    @property
    def sites_as_np(self) -> NDArray[np.float64]:
        """Sites currently used to calibrate the model as a float array.

        Returns:
            NDArray[np.float64]: The calibration sites as a NumPy array.
        """
        return self.remove_constants(self._sites)

    @property
    def sites_input(self) -> NDArray[np.float64]:
        """Input sites used to calibrate the model.

        Cached; invalidated when ``self._sites`` is reassigned.

        Returns:
            NDArray[np.float64]: The input portion of the calibration sites.
        """
        if self._sites_input_cache is None:
            self._sites_input_cache = np.atleast_2d(
                self.dataframe_to_float_ndarray(
                    self._flat_sites[self.nonconstant_variables]
                )
            )
        return self._sites_input_cache

    @property
    def sites_output(self) -> NDArray[np.float64]:
        """Output values used to calibrate the model.

        Returns:
            NDArray[np.float64]: The output portion of the calibration sites.
        """
        return np.atleast_2d(
            self.dataframe_to_float_ndarray(self._flat_sites[self.flat_outputs])
        )

    @property
    def nsites(self) -> int:
        """Number of sites in the model.

        Returns:
            int: The site count.
        """
        return len(self.sites)

    # ==============
    # |   Public   |
    # ==============

    def __init__(
        self,
        sites: pd.DataFrame,
        name: Optional[str] = None,
        comp_cost: float = 100,
        cache: str = None,
        cache_options: Optional[Union[CacheOptions, dict]] = None,
        logging: bool = False,
        interface: EvaluatorInfo = None,
        opt_problem: OptProblem = None,
        num_independent: int = None,
        num_dependent: int = None,
        options: Optional[BaseModel] = None,
        **kwargs,
    ) -> None:
        """Initialize the surrogate model.

        Args:
            sites: Sites to initialize the model with. Should include both
                variable and true response values.
            name: Name to give model for easier identification. Defaults to
                the model type name.
            comp_cost: Computational cost estimate. Defaults to 100.
            cache: Path to SQLite database for cached sites.
            cache_options: Options to modify caching behavior, as a
                ``CacheOptions`` instance or a dictionary.
            logging: When True the evaluator keeps track of every site.
            interface: EvaluatorInfo defining inputs and outputs.
            opt_problem: OptProblem defining the optimization problem.
            num_independent: Number of independent variables.
            num_dependent: Number of dependent variables.
            options: Pydantic model containing options for this surrogate model.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(
            name=name,
            comp_cost=comp_cost,
            cache=cache,
            cache_options=cache_options,
            logging=logging,
            interface=interface,
            opt_problem=opt_problem,
            num_independent=num_independent,
            num_dependent=num_dependent,
            options=options,
            **kwargs
        )

        # Sites can also be given with a column for each element of the array
        # variables. We store a column with an array in each row.
        sites = self._prepare_sites(sites)

        # ensure data is valid w.r.t. problem specification
        self.check_consistency_of_sites(sites)

        # Reset the caching internal variables
        self._invalidate_site_caches()

        # We want to make a copy of the sites passed in, and not modify them.
        # We also want to make sure there are no duplicates in the sites
        self._sites = self._remove_duplicate_sites(sites)

    def __call__(self, sites: pd.DataFrame, names: List[str] = None) -> None:
        """Predict the desired response values for the given sites.

        Note:
            The passed dataframe will be modified in place.

        Args:
            sites: Sites to get predicted response values at.
            names: Which responses are computed. Defaults to None (all).
        """
        return super().__call__(sites, names=names)

    def _evaluate(self, sites: pd.DataFrame, **kwargs):
        """Evaluate the surrogate model. Modifies the dataframe in place.

        Args:
            sites: The dataframe containing non-constant input values,
                updated with the responses.
            **kwargs: Additional keyword arguments.
        """
        # Only the inputs are needed. Response columns can be placeholders
        site_inputs = self.remove_constants(sites, include_outputs=False)
        results = self.eval_np(site_inputs[:, : self.nind], **kwargs)
        names = kwargs.get("names")

        # Without array responses each column of the results is a response
        if not any(isinstance(var, ArrayVariable) for var in self._opt_problem.responses):
            if names is not None:
                sites.loc[:, names] = results
            else:
                sites[self.outputs] = results
            return

        # The columns of the results are the elements of the responses. Array
        # responses are stored as one column that holds an array in each row.
        responses = {var.name: var for var in self._opt_problem.responses}
        if names is None:
            selected = list(self._opt_problem.responses)
        else:
            unknown = [name for name in names if name not in responses]
            if unknown:
                raise ValueError(f"{type(self).__name__}: unknown responses {unknown}")
            selected = [responses[name] for name in names]
        results_df = pd.DataFrame(results, columns=unroll_names_using_variables(selected))
        rolled = roll_data_frame_using_variables(results_df, selected)
        for var in selected:
            if isinstance(var, ArrayVariable):
                column = np.empty(len(rolled), dtype=object)
                for row, value in enumerate(rolled[var.name]):
                    column[row] = value
                sites[var.name] = column
            else:
                sites[var.name] = rolled[var.name].to_numpy()

    def update(self, add_sites: Union[pd.DataFrame, NDArray[np.float64]]) -> None:
        """Update the model with additional sites.

        Args:
            add_sites: Sites to add into the model. Should include variable
                and true response values.

        Raises:
            TypeError: If add_sites is not a DataFrame or NumPy array.
            ValueError: If the input array has the wrong number of columns or
                the DataFrame is missing required columns.
        """
        if not isinstance(add_sites, (pd.DataFrame, np.ndarray)):
            raise TypeError(
                "SurrogateModel: add_sites must be a DataFrame or NumPy array!"
                f" Received a {type(add_sites).__name__} instead."
            )

        # If we get a numpy array we convert it to the full DataFrame, adding in constant
        # variables and ensure the dimensions are right
        if isinstance(add_sites, np.ndarray):
            # Check that the dimensions are right
            num_names = self.nind + self.ndep
            if add_sites.shape[1] != num_names:
                raise ValueError(
                    type(self).__name__
                    + ": Input array has "
                    + "wrong number of columns! Expected array with "
                    + f"{num_names} columns but received array with "
                    + f"{add_sites.shape[1]}"
                )
            # Convert the passed in NumPy array to a DF
            add_sites_df = self._get_df_from_np(add_sites)
        else:
            # Accept a column for each element of an array variable as well
            add_sites = self._prepare_sites(add_sites)
            name_set = set(self.inputs + self.outputs)
            if not name_set.issubset(add_sites.columns):
                raise ValueError(
                    "Input DataFrame does not contain all variables and responses!"
                )
            # We use the passed in DataFrame
            add_sites_df = add_sites

        # Remove duplicates from the additions sites
        add_sites_df = self._remove_duplicate_sites(add_sites_df)

        # Combine the current model sites and the new model sites into a single DataFrame
        all_sites = pd.concat([self.sites, add_sites_df])
        apply_types_from_evaluator_info(all_sites, self.interface)

        # Remove duplicates
        all_sites = self._remove_duplicate_sites(all_sites)

        # Remove constant variable values
        all_sites_np = self.remove_constants(all_sites)

        nind = self.nind

        # The number of new sites
        new_sites_number = len(all_sites) - self.nsites

        # We now call the actual training method. Note that the training method
        # needs to update the sites via the _update_sites method.
        # We pass in the combined sites from the current model and the new sites
        self._def_update(
            sites_input=all_sites_np[:, :nind],
            sites_output=all_sites_np[:, nind:],
            new_sites_number=new_sites_number,
        )

    def _update_sites(
        self, sites_input: NDArray[np.float64], sites_output: NDArray[np.float64]
    ) -> None:
        """Store the sites used for training the model.

        Expands the information to include constant variables.
        ToDo: In the future we will also make sure any rolling / unrolling happens here.

        Args:
            sites_input: The input variable values for training.
            sites_output: The response values for training.
        """
        sites_np = np.hstack([sites_input, sites_output])
        self._sites = self._get_df_from_np(sites_np)

    def _get_df_from_np(self, sites_np: NDArray[np.float64]) -> pd.DataFrame:
        """Convert a NumPy array of sites (without constants) to a DataFrame.

        Args:
            sites_np: The NumPy array with floating point values for all sites.

        Returns:
            pd.DataFrame: A DataFrame with the fully expanded sites including
                constant variables.
        """
        # The columns of the array are the non-constant input elements followed
        # by the output elements
        flat_df = pd.DataFrame(
            sites_np, columns=self.nonconstant_variables + self.flat_outputs
        )

        # add constant elements to the dataframe
        for constant_name, constant_value in self._flat_constants().items():
            flat_df[constant_name] = constant_value

        # Array variables are rolled into one column. The columns follow the
        # order of the variables and then the responses.
        variables = list(self._opt_problem.variables) + list(
            self._opt_problem.responses
        )
        return roll_data_frame_using_variables(
            flat_df[self.flat_inputs + self.flat_outputs], variables
        )

    def to_dict(self) -> dict:
        """Save all information necessary to rebuild the model into a dictionary.

        Returns:
            dict: The dictionary containing all the information needed to rebuild
                this model.
        """
        return {
            "type": type(self).__name__,
            "info": self._def_to_dict(),
            "opt_problem": self._opt_problem.model_dump(),
            "version": version("standard_evaluator"),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, model_info: dict) -> "SurrogateModel":
        """Build a model from dictionary information.

        Parameters
        ----------
        model_info : dict
            Information needed to build the model. Should have the following:

            .. code-block:: python

                {
                    'type': 'TypeOfModel',
                    'info': {
                        # Parameters needed to build model
                    },
                    'opt_problem': {
                        # OptProblem serialized via model_dump()
                    },
                    'name': 'name_of_model',
                    'version': '6.0.0'
                }

        Returns
        -------
        SurrogateModel
            An instance of the model built using the provided information.

        Raises
        ------
        TypeError
            model_info is not a dictionary.
        KeyError
            model_info is missing necessary keys.
        NameError
            model_info['type'] is not a valid model type.
        ValueError
            Trying to instantiate a model with information from a different
            model.
        """
        # Make sure a dictionary was passed in
        if not isinstance(model_info, dict):
            raise TypeError(
                "SurrogateModel: model_info must be a dictionary! "
                f"Received a {type(model_info).__name__} instead."
            )

        # Make sure it has the required keys
        has_opt_problem = "opt_problem" in model_info
        has_legacy_problem = "problem" in model_info

        if has_opt_problem:
            required_keys = {"type", "info", "opt_problem", "name", "version"}
        elif has_legacy_problem:
            required_keys = {
                "type", "info", "problem", "name", "version",
                "design explorer version",
            }
        else:
            required_keys = {"type", "info", "opt_problem", "name", "version"}

        if not required_keys.issubset(model_info):
            raise KeyError(
                "SurrogateModel: model_info is missing the following "
                f'keys: {", ".join(required_keys.difference(model_info))}'
            )

        # Function was called using the abstract class
        if cls.__name__ == "SurrogateModel":
            # Get all available surrogate models
            children = cls.__subclasses__()

            # Check if type matches any of the model names
            for child in children:
                if model_info["type"].lower() == child.__name__.lower():
                    instance = child._def_from_dict(model_info)
                    break
            else:
                raise NameError(
                    f'SurrogateModel: {model_info["type"]} is not a '
                    "valid surrogate model! The valid models are:\n\n"
                    + "\n".join([child.__name__ for child in children])
                )

        # Function was called using a specific model
        else:
            # Make sure the type matches the class name
            if cls.__name__.lower() != model_info["type"].lower():
                raise ValueError(
                    f"{cls.__name__}: Cannot instantiate a "
                    f'{model_info["type"]} as a {cls.__name__}! Try using the '
                    "SurrogateModel.from_dict method instead."
                )

            # Instantiate the class with provided info
            instance = cls._def_from_dict(model_info)

        return instance

    def check_consistency_of_sites(self, sites: pd.DataFrame):
        """Validate that sites are consistent with the problem definition.

        Args:
            sites: Sites to be checked.

        Raises:
            TypeError: If sites is not a DataFrame.
            ValueError: If sites are missing input variables or fixed variable
                values do not match their bounds.
        """
        if not isinstance(sites, pd.DataFrame):
            raise TypeError(
                "SurrogateModel: sites not given as DataFrame!"
                f" Received a {type(sites).__name__} instead."
            )

        for var in self.inputs:
            if var not in sites:
                raise ValueError(
                    "SurrogateModel: sites given do not contain data for "
                    f" the input variable {var}."
                )

        # Check fixed variables using opt_problem bounds. For array variables
        # only the fixed elements are checked.
        constants = self._flat_constants()
        if constants:
            flat_sites = self._flat_frame(sites, list(self._opt_problem.variables))
            for name, fixed_value in constants.items():
                if name in flat_sites and not all(flat_sites[name] == fixed_value):
                    raise ValueError(
                        f"SurrogateModel: site data for {name} not in the fixed value {fixed_value}"
                    )

    def remove_constants(
        self, sites: pd.DataFrame, include_outputs: bool = True
    ) -> NDArray[np.float64]:
        """Strip constant variables from sites and return as a float array.

        Array variables are unrolled, so the columns of the result are the
        non-constant input elements followed by the output elements.

        Args:
            sites: Sites to be reduced to an array.
            include_outputs: When True the response values that are in
                ``sites`` are added after the input values. Set to False to
                get the inputs only, for example when ``sites`` holds
                placeholders for the responses.

        Returns:
            NDArray[np.float64]: Array of nonconstant input and output values.
        """
        self.check_consistency_of_sites(sites)

        variables = list(self._opt_problem.variables)
        columns = self.nonconstant_variables
        if include_outputs:
            variables += list(self._opt_problem.responses)
            columns = columns + self.flat_outputs
        flat_sites = self._flat_frame(sites, variables)
        cols = [var for var in columns if var in flat_sites]
        return self.dataframe_to_float_ndarray(flat_sites[cols])

    def check_input_array(self, site_inputs: np.ndarray) -> None:
        """Validate that site_inputs is an (m x nind) array.

        Args:
            site_inputs: Array whose rows are sites and columns are
                nonconstant variables.

        Raises:
            TypeError: If site_inputs is not an ndarray or has the wrong shape.
        """
        if not isinstance(site_inputs, np.ndarray):
            raise TypeError("SurrogateModel: Input is not an array as expected.")
        if np.shape(site_inputs)[1] != self.nind and len(np.shape(site_inputs)) == 2:
            raise TypeError(
                f"SurrogateModel: Input array does not have the "
                f"shape ( _," + str(self.nind) + ")."
            )

    def get_response_indices(self, names: List[str] = None) -> List[int]:
        """Get the indices of the responses in the names list.

        Args:
            names: List of response names to get indices for. If None, all
                responses are used.

        Returns:
            List[int]: List of indices for the requested responses.
        """
        flat_outputs = self.flat_outputs
        if names is None:
            return list(range(len(flat_outputs)))

        # An array response has one column for each of its elements. The
        # elements of a response are next to each other, in row-major order.
        element_indices = {}
        position = 0
        for var in self._opt_problem.responses:
            count = len(unroll_names_using_variables([var]))
            element_indices[var.name] = list(range(position, position + count))
            position += count

        response_indices = []
        for name in names:
            if name in element_indices:
                response_indices.extend(element_indices[name])
            else:
                # Also allow the name of a single element, such as 'ra[0]'
                response_indices.append(flat_outputs.index(name))
        return response_indices

    def eval_np(
        self, sites: np.ndarray, names: list = None, std_deviations: float = 0
    ) -> NDArray[np.float64]:
        """Predict the desired response values for the given sites.

        The mean prediction is produced by :meth:`_def_eval_np_mean`. When
        ``std_deviations`` is nonzero, the prediction is shifted by that many
        standard deviations away from the mean, which requires the model to
        provide a prediction variance (see :meth:`variance` and
        :meth:`supports_variance`).

        Args:
            sites: Sites to compute predicted response values.
            names: Which responses are computed. Defaults to None (all).
            std_deviations: Number of standard deviations to shift predictions
                from the mean. 0 returns mean predictions. Defaults to 0.

        Returns:
            NDArray[np.float64]: Predicted response values for the given sites.

        Raises:
            NotImplementedError: If ``std_deviations`` is nonzero and the model
                does not provide a prediction variance.
        """
        mean = self._def_eval_np_mean(sites, names)
        if std_deviations == 0:
            return mean
        if not self.supports_variance():
            raise NotImplementedError(
                f"{type(self).__name__}: does not support variance-based "
                "prediction, so a nonzero 'std_deviations' cannot be applied."
            )
        response_indices = self.get_response_indices(names)
        variance = self.variance(sites)[:, response_indices]
        return mean + std_deviations * np.sqrt(np.abs(variance))

    def variance(self, x: np.ndarray) -> NDArray[np.float64]:
        """Compute the prediction variance at the given points.

        The base implementation raises, as most models do not quantify
        uncertainty. Models that can (e.g. Kriging) override this and return an
        array of shape ``(n_pts, ndep)``.

        Args:
            x: Array (n_pts x nind) of points.

        Returns:
            NDArray[np.float64]: Array (n_pts x ndep) of estimated variances.

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError(
            f"{type(self).__name__}: does not support variance-based prediction."
        )

    def supports_variance(self) -> bool:
        """Whether this model can produce a prediction variance.

        Returns:
            bool: ``True`` if :meth:`variance` is implemented, else ``False``.
        """
        return False

    # ================
    # |   Abstract   |
    # ================

    @abstractmethod
    def _def_eval_np_mean(
        self, sites: np.ndarray, names: list = None
    ) -> NDArray[np.float64]:
        """Compute the mean response prediction for the given sites.

        This is the model-specific prediction with no variance-based shift.
        :meth:`eval_np` calls this and applies any ``std_deviations`` shift.

        Args:
            sites: Sites to compute predicted response values.
            names: Which responses are computed. Defaults to None (all).

        Returns:
            NDArray[np.float64]: Mean predicted response values for the sites.
        """

    @abstractmethod
    def _def_update(
        self,
        sites_input: NDArray[np.float64],
        sites_output: NDArray[np.float64],
        new_sites_number: int,
    ):
        """Define how the model should be updated when additional sites are added.

        Args:
            sites_input: The variable values including existing and new sites.
            sites_output: The response values including existing and new sites.
            new_sites_number: The number of new sites.
        """

    @abstractmethod
    def _def_to_dict(self) -> dict:
        """Define the information needed to rebuild the model.

        The dictionary that is returned will be assigned to the 'info' key
        of the model dictionary.

        Returns:
            dict: Dictionary containing the parameters, site data, etc.
                needed to rebuild the model.
        """

    @classmethod
    def _opt_problem_class(cls) -> type[OptProblem]:
        """Return the OptProblem class used to validate a stored ``opt_problem``.

        A subclass whose OptProblem has extra fields overrides this method and
        returns its own OptProblem subclass. Otherwise pydantic drops the extra
        fields when the model is rebuilt with ``from_dict``.

        Returns:
            type[OptProblem]: The class used by ``_def_from_dict``. Defaults to
            the Standard Evaluator ``OptProblem``.
        """
        return OptProblem

    @classmethod
    @abstractmethod
    def _def_from_dict(cls, model_info: dict) -> "SurrogateModel":
        """Define how the model gets rebuilt from the provided model information.

        Args:
            model_info: Dictionary containing model information.

        Returns:
            SurrogateModel: Instantiated model built from the given information.
        """
