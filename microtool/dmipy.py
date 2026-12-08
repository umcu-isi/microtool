from __future__ import annotations

import warnings
from copy import deepcopy
from typing import Dict, List, Optional, Union, Tuple, Sequence

import numpy as np
from dmipy_fit.core.acquisition_scheme import (
    AcquisitionScheme as DmipyAcquisitionSchemeWithWaveform,
    DmipyAcquisitionScheme,
    acquisition_scheme_from_bvalues,
)
from dmipy_fit.core.fitted_modeling_framework import FittedMultiCompartmentModel
from dmipy_fit.core.modeling_framework import ModelProperties as SingleDmipyModel
from dmipy_fit.core.modeling_framework import MultiCompartmentModel

from .acquisition_scheme import DiffusionAcquisitionScheme, \
    DiffusionAcquisitionSchemeBValue, DiffusionAcquisitionSchemeDelta, \
    DiffusionAcquisitionScheme_OGSE
from .constants import BASE_SIGNAL_KEY
from .scanner_parameters import ScannerParameters, default_scanner
from .tissue_model import TissueModel, TissueParameter, TissueModelDecorator, FittedModel
from .utils.unit_registry import unit, cast_to_ndarray

# dmipy wants b0 measurements but we are happy to handle schemes without b0 measuerements
warnings.filterwarnings('ignore', 'No b0 measurements were detected.*')


dmipy_to_microtool_name = {
    "bvalues": "B-Values",
    "delta": "DiffusionPulseDuration",
    "Delta": "DiffusionPulseInterval",
    "gradient_directions": "b-vectors",
    "gradient_strengths": "DiffusionPulseMagnitude",
}


# TODO: deal with fractional parameter relations!
def get_parameters(multi_model: MultiCompartmentModel) -> Dict[str, TissueParameter]:
    """
    Compiles a dictionary of all tissue parameters present in the given multi-compartment model.
    These are wrapped in the microtool TissueParameter wrapper. Parameter linking and optimization flags are extracted.

    :param multi_model: A dmipy multi-compartment model.
    :return: A dictionary of tissue parameters
    """

    # Iterate over all tissue models in the MultiCompartmentModel.
    parameters = {}
    for model, model_name in zip(multi_model.models, multi_model.model_names):
        # Iterate over all scalar and vector parameters in the tissue model.
        for parameter_name in model.parameter_names:
            value = np.array(getattr(model, parameter_name), dtype=np.float64, copy=True)
            scales = model.parameter_scales[parameter_name]
            cardinality = model.parameter_cardinality[parameter_name]
            bounds = model.parameter_ranges[parameter_name]

            scaled_bounds = get_scaled_bounds(bounds, scales)
            # Determine if the parameter is fixed in the multi-compartment model before wrapping
            linked_or_fixed = False

            # dmipy removes any fixed or linked parameters from MultiCompartentModel names.
            if model_name + parameter_name not in multi_model.parameter_names:
                linked_or_fixed = True

            if value is None:
                raise ValueError(f'Parameter {parameter_name} of model {model_name} has no value.')
            if np.any(np.isnan(value)):
                raise ValueError(f'Parameter {parameter_name} of model {model_name} has a nan value.')
            # Iterate over vector parameters and add their elements as scalar tissue parameters.
            for i in range(cardinality):
                # Determine whether the tissue parameter was fixed before wrapping
                index_postfix = '' if cardinality == 1 else f'_{i}'
                parameters[model_name + parameter_name + index_postfix] = TissueParameter(
                    value=float(value[i]) if cardinality > 1 else float(value),
                    scale=scales[i] if cardinality > 1 else scales,
                    # non fixed or linked parameters can be included in the optimization.
                    optimize=not linked_or_fixed,
                    fit_bounds=(*scaled_bounds[i],)
                )

    return parameters


def get_scaled_bounds(bounds: Union[Tuple[List[float]], List[float]],
                      scales: Union[np.ndarray, float]) -> List[List[float]]:
    """
    Scales the bounds back to the order of magnitude scales.

    :param bounds:
    :param scales:
    :return: The bounds at the length scale of the parameter
    """
    if isinstance(scales, np.ndarray):
        # Arrays with bounds and scales.
        return [[bound[0] * scale, bound[1] * scale] for bound, scale in zip(bounds, scales)]
    else:
        return [[bounds[0] * scales, bounds[1] * scales]]


def convert_diffusion_scheme2dmipy_scheme(
        scheme: Union[DiffusionAcquisitionScheme, DiffusionAcquisitionSchemeBValue,
                      DiffusionAcquisitionSchemeDelta, DiffusionAcquisitionScheme_OGSE]) -> DmipyAcquisitionScheme:
    """
    Takes in a scheme from the microtool toolbox and returns a scheme for the dmipy toolbox. It should be noted that the
    dmipy toolbox takes SI unit acquisition parameters only. Therefore we convert the microtool parameters.
    OGSE schemes are converted to a waveform-backed dmipy-fit scheme so that their oscillation frequency and gradient
    waveform are retained. The legacy PGSE conversion remains b-value based.

    :param scheme: DiffusionAcquisitionScheme
    :return: DmipyAcquisitionScheme
    """
    if not isinstance(scheme, (DiffusionAcquisitionScheme, DiffusionAcquisitionSchemeBValue, 
                               DiffusionAcquisitionSchemeDelta, DiffusionAcquisitionScheme_OGSE)):
        raise TypeError(f"scheme is of type {type(scheme)}, we expected an {DiffusionAcquisitionScheme}")
    # Downcast pint-wrapped arrays to plain numpy arrays.
    b_values = cast_to_ndarray(scheme.b_values, unit_str='s/mm²') * 1e6
    b_vectors = cast_to_ndarray(scheme.b_vectors, unit_str='dimensionless')
    pulse_durations = cast_to_ndarray(scheme.pulse_durations, unit_str='s')
    pulse_intervals = cast_to_ndarray(scheme.pulse_intervals, unit_str='s')

    if isinstance(scheme, DiffusionAcquisitionScheme_OGSE):
        slew_rate = scheme.scanner_parameters.s_max
        if hasattr(slew_rate, "to"):
            slew_rate = slew_rate.to("T/m/s").magnitude
        return DmipyAcquisitionSchemeWithWaveform.from_ogse(
            b_values,
            b_vectors,
            oscillation_frequency=scheme.n_periods / pulse_durations,
            gradient_duration=pulse_durations,
            shape="trapezoid",
            Delta=pulse_intervals,
            TE=cast_to_ndarray(scheme.echo_times, unit_str='s'),
            n_t=2000,
            slew_rate=float(slew_rate),
        )

    return acquisition_scheme_from_bvalues(
        b_values,
        b_vectors,
        pulse_durations,
        pulse_intervals,
    )


def convert_dmipy_scheme2diffusion_scheme(scheme: DmipyAcquisitionScheme,
                                          scanner_parameters: ScannerParameters = default_scanner) \
        -> Union[DiffusionAcquisitionScheme, DiffusionAcquisitionScheme_OGSE]:
    """
    Takes a scheme from the dmipy toolbox and converts to scheme from microtool toolbox. We convert units since
    microtool has non SI units.

    :param scheme: DmipyAcquisitionScheme
    :param scanner_parameters: Scanner specific parameters
    :return: DiffusionAcquisitionScheme
    """
    if not isinstance(scheme, DmipyAcquisitionScheme):
        raise TypeError(f"scheme is of type {type(scheme)}, we expected an {DmipyAcquisitionScheme}")

    b_values = scheme.bvalues * 1e-6 * unit('s/mm²')  # convert to s/mm² from s/m²
    b_vectors = scheme.gradient_directions
    pulse_durations = scheme.delta * unit('s')
    pulse_intervals = scheme.Delta * unit('s')
    if isinstance(scheme, DmipyAcquisitionSchemeWithWaveform):
        ogse_measurements = np.asarray(scheme.oscillation_frequency) > 0
        if np.any(ogse_measurements):
            if not np.all(ogse_measurements):
                raise ValueError("Mixed PGSE/OGSE schemes cannot be represented as a MICROtool diffusion scheme.")
            return DiffusionAcquisitionScheme_OGSE.from_bvals(
                b_values,
                b_vectors,
                pulse_durations,
                pulse_intervals,
                n_periods=np.asarray(scheme.n_oscillation_cycles, dtype=int),
                echo_times=scheme.TE * unit('s'),
                scanner_parameters=scanner_parameters,
            )
    if scheme.TE is None:
        return DiffusionAcquisitionScheme.from_bvals(b_values, b_vectors, pulse_durations, pulse_intervals,
                                                     scanner_parameters=scanner_parameters)
    else:
        echo_times = scheme.TE * unit('s')
        return DiffusionAcquisitionScheme.from_bvals(b_values, b_vectors, pulse_durations, pulse_intervals,
                                                     echo_times, scanner_parameters=scanner_parameters)


class DmipyMultiTissueModel(TissueModel):
    """
    Wrapper for the MultiCompartment models used by dmipy. Note that the parameters need to be initialized in the
    dmipy model otherwise a value error is raised.
    """
    _model: MultiCompartmentModel  # Reminder that we store the dmipy multicompartment model in this attribute

    def __init__(self,
                 model: Union[MultiCompartmentModel, SingleDmipyModel, Sequence[SingleDmipyModel]],
                 volume_fractions: Union[Sequence[float], float] = None):
        """
        :param model: Either a MultiCompartment model, a single Dmipy model or a sequence of Dmipy models.
            Models created from Dmipy toolbox are to be stored as MultiCompartment instances as to utilize
            the associated functionalities for signal generation, fitting and more, which are absent in Model classes.
        :param volume_fractions: The relative volume fractions of the models (order in the same way you initialized the
                                 multi-compartment model)
        """
        if not isinstance(model, MultiCompartmentModel):
            if isinstance(model, list):
                model = MultiCompartmentModel(model)
            else:
                model = MultiCompartmentModel([model])

        # Extract the tissue parameters from individual models and convert to 'scalars'. (makes parameter dict)
        parameters = get_parameters(model)

        # -------------------- Set up volume fractions if there are multiple models
        if model.N_models > 1:
            if volume_fractions is None:
                raise ValueError("Provide volume fractions if composite tissue models are used.")
            # Get the ordered partial volume names from the model
            vf_keys = model.partial_volume_names
            # check if the volume_fractions match the length of this dictionary
            if len(volume_fractions) != len(vf_keys):
                raise ValueError("Number of volume fractions does not match the number of models.")
            if np.array(volume_fractions).sum() != 1:
                raise ValueError("Volume fractions do not sum up to 1.")
            # Including the volume fractions as TissueParameters to the DmipyMultiTissueModel
            for i, key in enumerate(vf_keys):
                parameters.update({key: TissueParameter(value=volume_fractions[i], scale=1., fit_bounds=(0.0, 1.0))})

        # Add S0 as a tissue parameter (to be excluded in parameters extraction etc.)
        parameters.update({BASE_SIGNAL_KEY: TissueParameter(value=1.0, scale=1.0, optimize=False, fit_flag=False)})
        self._model = model
        super().__init__(parameters)

    def __call__(self, scheme: Union[DiffusionAcquisitionScheme, DiffusionAcquisitionSchemeBValue,
                                     DiffusionAcquisitionSchemeDelta, DiffusionAcquisitionScheme_OGSE]) -> np.ndarray:
        # Convert the microtool scheme to a dmipy compatible scheme.
        dmipy_scheme = convert_diffusion_scheme2dmipy_scheme(scheme)

        # Computing the signal that the individual compartments would generate given the acquisition scheme
        signals = compute_compartment_signals(self._model, dmipy_scheme)

        if self._model.N_models == 1:
            # a single compartment does not have partial volumes so we just multiply by 1
            partial_volumes = 1.0
        else:
            # getting partial volumes as array
            partial_volumes = np.array([self[pv_name].value for pv_name in self._model.partial_volume_names])

        # multiply the computed signals of individual compartments by the partial volumes and s0.
        return self[BASE_SIGNAL_KEY].value * np.sum(partial_volumes * signals, axis=-1)

    @property
    def dmipy_model(self) -> MultiCompartmentModel:
        return self._model

    def set_scaled_parameters(self, new_parameter_values: np.ndarray) -> None:
        super().set_scaled_parameters(new_parameter_values)
        
        if self._model.N_models > 1:
            vf_names = self._model.partial_volume_names
            dependent_vf = vf_names[-1]
            self[dependent_vf].value = 1.0 - sum(
                self[name].value for name in vf_names[:-1]
            )

        k = 0
        for model, model_name in zip(self._model.models, self._model.model_names):
            for parameter_name in model.parameter_names:
                par_size = model.parameter_cardinality[parameter_name]
                setattr(model, parameter_name,
                        new_parameter_values[k:(k + par_size)] * model.parameter_scales[parameter_name])
                k += par_size

    def set_scaled_fit_parameters(self, new_values: np.ndarray) -> None:
        super().set_scaled_fit_parameters(new_values)

        j = 0
        k = 0
        for model, model_name in zip(self._model.models, self._model.model_names):
            for parameter_name in model.parameter_names:
                par_size = model.parameter_cardinality[parameter_name]
                if self.include_fit[k]:
                    value = new_values[j:(j + par_size)]
                    if value.size == 0:
                        raise ValueError("Insufficient parameters in vector")
                    setattr(model, parameter_name, value * model.parameter_scales[parameter_name])
                    j += par_size
                k += par_size

    def fit(self, scheme: Union[DiffusionAcquisitionScheme, DiffusionAcquisitionSchemeBValue,
                                DiffusionAcquisitionSchemeDelta, DiffusionAcquisitionScheme_OGSE],
            signal: np.ndarray, **fit_options) -> FittedDmipyModel:
        dmipy_scheme = convert_diffusion_scheme2dmipy_scheme(scheme)

        result = self._model.fit(dmipy_scheme, signal, **fit_options)

        fit_s0 = self[BASE_SIGNAL_KEY].fit_flag
        if fit_s0:
            fitted_s0 = np.asarray(result.S0, dtype=float)
            if fitted_s0.size == 1:
                self[BASE_SIGNAL_KEY].value = float(fitted_s0.item())

        return FittedDmipyModel(self, result, include_s0=fit_s0)

    def set_initial_parameters(self, parameters: Dict[str, np.ndarray]) -> None:
        """
        Sets the initial guess on the _model attribute of this class.
        For this to work it is important that this method is called using parameter dict formatted using dmipy naming.
        :param parameters: Parameter dict formatted according to dmipy naming
        :return:
        """
        for name, value in parameters.items():
            if name in self._model.parameter_names:
                self._model.set_initial_guess_parameter(name, value)

    def _dmipy_fix_parameters(self, fix_parameter: str, fix_value: float) -> None:
        """
        Wrapper for Dmipy's own MultiComparmentModel function that sets fixed model parameters

        :fix parameter: string of parameter to fix
        :fix_value: value to fix the paramter to
        :return: nothing
        """
        self._model.set_fixed_parameter(fix_parameter, fix_value)
        
        parameters = get_parameters(self._model)
        super().__init__(parameters)

    def get_dependencies(self) -> list:
        """
        Obtains model dependencies from Dmipy package as defined by each model class
        
        :return: list with model parameter dependencies     
        """
        requirements = []     
        for model in self._model.models:
            # Obtain from dmipy model the required acquisition parameters
            parameters = model._required_acquisition_parameters           
            translated_params = [dmipy_to_microtool_name[param] for param in parameters]
    
            requirements = requirements + translated_params
            
        requirement_list = list(set(requirements))  # Remove duplicates and translate back to list
        
        return requirement_list

    def check_dependencies(self, scheme: DiffusionAcquisitionScheme):
        """
        Method for consistency check-up between model requirements and defined scheme parameters
    
        """
        model_requirements = self.get_dependencies()
            
        # If any of these parameters is not set for optimization, raise warning
        for param in model_requirements:

            # B-values and b-vectors computed from established parameter relations.
            if param in ['B-Values', 'b-vectors']:
                continue
            elif scheme[param].fixed:
                warnings.warn(f"Parameter {param} is fixed, but it should be optimized for the model.")
                    
        return model_requirements


class FittedDmipyModel(FittedModel):
    def __init__(
        self,
        dmipymodel: DmipyMultiTissueModel,
        dmipyfitresult: FittedMultiCompartmentModel,
        include_s0: bool = False,
    ):
        # storing microtool model
        self._model = dmipymodel
        # storing dmipy fit result
        self.dmipyfitresult = dmipyfitresult
        self._include_s0 = include_s0

    @property
    def fitted_parameters(self) -> Dict[str, np.ndarray]:
        # TODO: self.dmipyfitresult is a FittedMultiCompartmentModel, so why are there dmipy parameter names in there?
        # Extracting the fitted parameter vector
        dmipy_pars = self.dmipyfitresult.fitted_parameters

        # Get the correct dict formatting from the tissue model.
        parameters = get_microtool_parameters(self._model.dmipy_model, dmipy_pars)
        if self._include_s0:
            parameters[BASE_SIGNAL_KEY] = np.asarray(
                self.dmipyfitresult.S0
            ).squeeze()
        return parameters

    @property
    def print_fit_information(self) -> Optional[dict]:
        return None


# TODO: Do we need this?
class CascadeFitDmipy(TissueModelDecorator):
    """
    Use this decorator to add dmipytissuemodels that should be fitted before to initialize parameter values in more
    complex models
    """

    # just a reminder of the attribute names we are adding
    # (this is where we store the complex model)
    _original: DmipyMultiTissueModel
    # storing the first model that we need to fit
    _simple_model: DmipyMultiTissueModel
    # a map of the complex model parameter names as values and simple parameter names as keys
    _parameter_map: Dict[str, str]

    def __init__(self, complex_model: DmipyMultiTissueModel, simple_model: DmipyMultiTissueModel,
                 parameter_map: Dict[str, str]):
        # TODO check that simple model is indeed simpler than complex model

        super().__init__(complex_model)
        self._simple_model = deepcopy(simple_model)

        # TODO check parameter map for correct names etc
        self._parameter_map = parameter_map

    def fit(self, scheme: DiffusionAcquisitionScheme, signal: np.ndarray, **fit_options):
        # fit simple model
        simple_fit = self._simple_model.fit(scheme, signal, **fit_options)

        # extract the dmipyfitresult fitted parameters (i.e. the fit result in dmipy formatting)
        simple_parameters = simple_fit.dmipyfitresult.fitted_parameters

        # map parameters to initial values for complex model
        initial_values = self._name_map2value_map(simple_parameters, self._parameter_map)
        self._original.set_initial_parameters(initial_values)

        # fit complex model
        return self._original.fit(scheme, signal, **fit_options)

    @staticmethod
    def _name_map2value_map(fit_values: Dict[str, np.ndarray], name_map: Dict[str, str]) -> Dict[str, np.ndarray]:
        """
        :param fit_values: The fitted simple parameters
        :param name_map: The simple parameters that serve as
        :return:
        """
        value_map = {}
        for simple_name in name_map.keys():
            complex_name = name_map[simple_name]
            value_map[complex_name] = fit_values[simple_name]
        return value_map


def compute_compartment_signals(dmipy_model: MultiCompartmentModel,
                                dmipy_scheme: DmipyAcquisitionScheme) -> np.ndarray:
    """

    :param dmipy_model: a dmipy multi-compartment model
    :param dmipy_scheme: a dmipy acquisition scheme
    :return: signal array of shape (N_measures, N_models)
    """
    # array for storing signal from individual compartments
    signals = np.zeros((dmipy_scheme.number_of_measurements, dmipy_model.N_models), dtype=float)

    # iterate over the individual models in the multi-compartment model
    for i, (model, model_name) in enumerate(zip(dmipy_model.models, dmipy_model.model_names)):

        # making a single compartment multi compartment (I know its stupid)
        # This is so we can generate signal from this
        single_compartment = MultiCompartmentModel([model])
        single_model_name = single_compartment.model_names[0]

        # Extracting the parameter dictionary
        parameters = {}
        for parameter_name in model.parameter_names:
            value = np.array(getattr(model, parameter_name), dtype=np.float64, copy=True)
            parameters[single_model_name + parameter_name] = value

        signals[:, i] = single_compartment.simulate_signal(dmipy_scheme, parameters)

    return signals


def get_microtool_parameters(model: MultiCompartmentModel, dmipy_pars: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Converts dictionary of dmipy parameters to microtool parameters

    :param model: a dmipy multi-compartment model
    :param dmipy_pars: dmipy parameter dictionary
    :return: microtool compatible parameter dictionary
    """
    parameters = {}
    for dmipy_name, dmipy_value in dmipy_pars.items():
        # decide how to add to dict based on the cardinality
        cardinality = model.parameter_cardinality[dmipy_name]
        if cardinality == 1:
            # if we have scalar parameters microtool and dmipy treatment is the same
            parameters[dmipy_name] = dmipy_value
        else:
            # for vector parameters we split to scalars and append an index to the name
            for i in range(cardinality):
                parameters[dmipy_name + f'_{i}'] = dmipy_value[:, i]

    return parameters
