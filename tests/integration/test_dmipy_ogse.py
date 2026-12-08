import numpy as np
import pytest

from dmipy_fit.signal_models.sphere_models import S4SphereGaussianPhaseApproximation

from microtool.acquisition_scheme import (
    DiffusionAcquisitionScheme,
    DiffusionAcquisitionScheme_OGSE,
)
from microtool.dmipy import (
    DmipyMultiTissueModel,
    convert_diffusion_scheme2dmipy_scheme,
    convert_dmipy_scheme2diffusion_scheme,
)
from microtool.scanner_parameters import ScannerParameters


def _scheme(protocol):
    n_measurements = 5
    directions = np.tile([1.0, 0.0, 0.0], (n_measurements, 1))
    if protocol == "pgse":
        magnitudes = np.array([0.0, 0.03, 0.045, 0.06, 0.075])
    else:
        magnitudes = np.array([0.0, 0.12, 0.18, 0.24, 0.30])
    durations = np.full(n_measurements, 0.02)
    intervals = np.full(n_measurements, 0.04)
    echo_times = np.full(n_measurements, 0.08)
    scanner = ScannerParameters(
        t_90=2e-3,
        t_180=3.5e-3,
        t_half=12e-3,
        g_max=0.4,
        s_max=1300,
    )

    if protocol == "pgse":
        return DiffusionAcquisitionScheme(
            magnitudes,
            directions,
            durations,
            intervals,
            echo_times=echo_times,
            scanner_parameters=scanner,
        )

    return DiffusionAcquisitionScheme_OGSE(
        n_periods=np.ones(n_measurements, dtype=int),
        pulse_magnitude=magnitudes,
        gradient_directions=directions,
        pulse_durations=durations,
        pulse_intervals=intervals,
        echo_times=echo_times,
        scanner_parameters=scanner,
    )


@pytest.mark.parametrize("protocol", ["pgse", "ogse"])
def test_sphere_signal_uses_selected_acquisition(protocol):
    scheme = _scheme(protocol)
    model = S4SphereGaussianPhaseApproximation(diameter=6e-6)
    wrapped_model = DmipyMultiTissueModel(model)

    dmipy_scheme = convert_diffusion_scheme2dmipy_scheme(scheme)
    signal = wrapped_model(scheme)

    np.testing.assert_allclose(signal, model(dmipy_scheme), rtol=1e-10)
    assert signal.shape == (scheme.pulse_count,)
    assert np.all(np.isfinite(signal))

    if protocol == "ogse":
        np.testing.assert_allclose(dmipy_scheme.oscillation_frequency, scheme.frequency)
        assert dmipy_scheme._G is not None
        assert np.all(dmipy_scheme.gradient_rise_time[1:] > 0)
        converted_back = convert_dmipy_scheme2diffusion_scheme(dmipy_scheme)
        assert isinstance(converted_back, DiffusionAcquisitionScheme_OGSE)
        np.testing.assert_array_equal(converted_back.n_periods, scheme.n_periods)


def test_ogse_sphere_diameter_fit():
    scheme = _scheme("ogse")
    true_diameter = 6e-6
    signal = DmipyMultiTissueModel(
        S4SphereGaussianPhaseApproximation(diameter=true_diameter)
    )(scheme)

    model = DmipyMultiTissueModel(
        S4SphereGaussianPhaseApproximation(diameter=10e-6)
    )
    fitted = model.fit(
        scheme,
        signal,
        solver="brute2fine",
        Ns=5,
        maxiter=50,
        use_parallel_processing=False,
    )
    fitted_diameter = next(
        value for name, value in fitted.fitted_parameters.items()
        if name.endswith("diameter")
    )

    assert fitted_diameter == pytest.approx(true_diameter, rel=0.1)
