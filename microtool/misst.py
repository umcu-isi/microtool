import os.path
from typing import Optional, Dict
import numpy as np

from .acquisition_scheme import DiffusionAcquisitionScheme
from .tissue_model import FittedModelMinimize, TissueModel, TissueParameter
from scipy.optimize import least_squares
from copy import deepcopy

matlab_engine_help = 'https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html'

try:
    import matlab
    import matlab.engine
    from matlab import double
except ImportError:
    raise ImportError(
        'MISST models require the MATLAB engine API for Python, which was not found. Install it as described in: '
        f'{matlab_engine_help}'
    ) from None

_matlab_engine: Optional[matlab.engine.MatlabEngine] = None
_helper_initialized: bool = False


def _ensure_matlab_helper(engine):
    """
    Creates a lightweight MATLAB helper function in tempdir that:
    1. Runs wave_form -> MMConstants (cached in persistent memory) -> SynthMeas in a single call.
    2. Avoids shipping large GEN waveform matrices back and forth between Python and MATLAB.
    """
    global _helper_initialized
    if _helper_initialized:
        return

    helper_code = """
function [sig, jac] = microtool_misst_eval(model, misst_scheme, need_jac)
    persistent cached_key cached_constants

    protocol.pulseseq = 'GEN';
    protocol.G = wave_form(misst_scheme);
    protocol.tau = misst_scheme.tau;

    if ~strcmp(misst_scheme.pulseseq, 'PGSE')
        key = sprintf('%s_%s_%.12g', model.name, sprintf('%.12g_', model.params), misst_scheme.tau);
        if isempty(cached_key) || ~strcmp(cached_key, key)
            base_fields = fieldnames(protocol);
            full_proto = MMConstants(model, protocol);
            all_fields = fieldnames(full_proto);
            extra = struct();
            for i = 1:numel(all_fields)
                f = all_fields{i};
                if ~ismember(f, base_fields)
                    extra.(f) = full_proto.(f);
                end
            end
            cached_key = key;
            cached_constants = extra;
        end
        extra_fields = fieldnames(cached_constants);
        for i = 1:numel(extra_fields)
            protocol.(extra_fields{i}) = cached_constants.(extra_fields{i});
        end
    end

    if need_jac
        [sig, jac] = SynthMeas(model, protocol);
    else
        sig = SynthMeas(model, protocol);
        jac = [];
    end
end
"""
    tmp_dir = engine.tempdir()
    helper_path = os.path.join(tmp_dir, "microtool_misst_eval.m")
    with open(helper_path, "w") as f:
        f.write(helper_code)
    engine.addpath(tmp_dir, nargout=0)
    _helper_initialized = True


def _get_matlab_engine():
    global _matlab_engine
    if _matlab_engine is None:
        print('Starting MATLAB engine...')
        _matlab_engine = matlab.engine.start_matlab()
        version = _matlab_engine.version('-release')
        print(f'MATLAB {version} started.')
    _ensure_matlab_helper(_matlab_engine)
    return _matlab_engine


def set_misst_path(path: str):
    """
    Sets the path to the Microstructure Imaging Sequence Simulation ToolBox.
    Get it from: https://www.nitrc.org/projects/misst

    :param path: Location of the MISST package.
    :raises ValueError: The given path does not exist.
    """
    if os.path.isdir(path):
        engine = _get_matlab_engine()
        all_paths = engine.genpath(path)
        engine.addpath(all_paths, nargout=0)
    else:
        raise ValueError('The given path does not exist.')


def convert_acquisition_scheme(scheme: DiffusionAcquisitionScheme, tau: float = 1e-4):
    seq_name = scheme.name

    g_vals = scheme["DiffusionPulseMagnitude"].values.astype(float).ravel().tolist()
    smalldel_array = np.asarray(scheme.pulse_durations, dtype=float).ravel()
    smalldel_vals = smalldel_array.tolist()
    delta_vals = scheme["DiffusionPulseInterval"].values.astype(float).ravel().tolist()
    grad_dirs = scheme.b_vectors.astype(float).tolist()

    m_meas = len(g_vals)

    protocol = {
        "pulseseq": "TWOGSE" if seq_name == "OGSE" else seq_name,
        "G": double(g_vals),
        "grad_dirs": double(grad_dirs),
        "smalldel": double(smalldel_vals),
        "delta": double(delta_vals),
        "tau": float(tau),
    }

    if seq_name == "OGSE":
        n_periods = np.asarray(scheme.n_periods, dtype=float).ravel()
        if len(n_periods) != m_meas:
            raise ValueError("n_periods must have one value per measurement.")
        if len(smalldel_array) != m_meas:
            raise ValueError("pulse_durations must have one value per measurement.")

        freq = np.zeros(m_meas, dtype=float)
        valid = smalldel_array > 0
        freq[valid] = n_periods[valid] / smalldel_array[valid]

        protocol["omega"] = double((2.0 * np.pi * freq).tolist())
        protocol["slew_rate"] = double([9200.0] * m_meas)
        protocol["apodisedcos"] = 1
        protocol["mirror"] = 0

    return protocol


class MisstTissueModel(TissueModel):
    def __init__(self, name: str, parameters: Dict[str, TissueParameter], tau: float = 1e-4):
        super().__init__(parameters)
        self.tau = float(tau)

        self.update({**parameters, 'S0': TissueParameter(value=1.0, scale=1.0, optimize=False)})

        self._model = {
            'name': name,
            'params': double([p.value for p in parameters.values()])
        }

    def _sync_matlab_model(self):
        param_vals = [self[k].value for k in self if k != 'S0']
        self._model['params'] = double(param_vals)

    def __call__(self, scheme: DiffusionAcquisitionScheme) -> np.ndarray:
        engine = _get_matlab_engine()
        self._sync_matlab_model()
        misst_scheme = convert_acquisition_scheme(scheme, tau=self.tau)

        sig_raw = engine.microtool_misst_eval(self._model, misst_scheme, False, nargout=1)
        s0 = self['S0'].value
        return s0 * np.asarray(sig_raw, dtype=float).ravel()

    def scaled_jacobian(self, scheme: DiffusionAcquisitionScheme) -> np.ndarray:
        engine = _get_matlab_engine()
        self._sync_matlab_model()
        misst_scheme = convert_acquisition_scheme(scheme, tau=self.tau)

        sig_raw, jac_raw = engine.microtool_misst_eval(self._model, misst_scheme, True, nargout=2)

        jac = np.asarray(jac_raw, dtype=float)
        signal = np.asarray(sig_raw, dtype=float).reshape(-1, 1)

        s0 = self['S0'].value
        jac_full = np.concatenate([s0 * jac, signal], axis=1)

        parameter_names = [name for name in self if name != 'S0'] + ['S0']
        scales = np.array([self[name].scale for name in parameter_names], dtype=float)

        if jac_full.shape[1] != len(scales):
            raise ValueError(
                f"Jacobian has {jac_full.shape[1]} columns, "
                f"but {len(scales)} parameter scales were provided."
            )

        jac_full *= scales[np.newaxis, :]
        return jac_full[:, self.include_optimize]
    
    def fit(
            self,
            scheme: DiffusionAcquisitionScheme,
            signal: np.ndarray,
            method: str = "trf",
            max_nfev: int = 150,
            **fit_options,
        ) -> FittedModelMinimize:

            signal = np.asarray(signal, dtype=float).ravel()

            fit_names = [name for name, parameter in self.items() if parameter.fit_flag]
            if not fit_names:
                raise ValueError("No parameters have fit_flag=True.")

            scales = np.array([self[name].scale for name in fit_names], dtype=float)
            initial_values = np.array([self[name].value for name in fit_names], dtype=float)
            lower = np.array([self[name].fit_bounds[0] for name in fit_names], dtype=float)
            upper = np.array([self[name].fit_bounds[1] for name in fit_names], dtype=float)

            if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
                raise ValueError("All fitted parameter scales must be positive.")

            x0 = initial_values / scales
            bounds = (lower / scales, upper / scales)

            optimization_model = deepcopy(self)
            misst_parameter_names = [name for name in optimization_model if name != "S0"]

            def residual_fn(x):
                for name, value, scale in zip(fit_names, x, scales):
                    optimization_model[name].value = float(value * scale)

                if hasattr(optimization_model, "_model") and "_model" in optimization_model.__dict__:
                    optimization_model._model["params"] = double(
                        [optimization_model[name].value for name in misst_parameter_names]
                    )

                predicted = np.asarray(optimization_model(scheme), dtype=float).ravel()

                if predicted.shape != signal.shape:
                    raise ValueError(
                        f"Predicted signal shape {predicted.shape} does not match measured signal shape {signal.shape}."
                    )

                return predicted - signal

            result = least_squares(
                residual_fn,
                x0=x0,
                bounds=bounds,
                method=method,
                max_nfev=max_nfev,
                ftol=1e-5,
                xtol=1e-5,
                verbose=2,
                **fit_options,
            )

            fitted = optimization_model
            for name, value, scale in zip(fit_names, result.x, scales):
                fitted[name].value = float(value * scale)

            if hasattr(fitted, "_model") and "_model" in fitted.__dict__:
                fitted._model["params"] = double(
                    [fitted[name].value for name in misst_parameter_names]
                )

            return FittedModelMinimize(fitted, result)
