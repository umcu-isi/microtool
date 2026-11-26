"""
This module contains all functions and classes involved in the monte carlo simulation of acquisition schemes
and how the noise distribution affects the estimated tissueparameters.

IMPORTANT: Always execute run inside a if name main clause! otherwise the parralel processing throws a cryptic error
"""
import pathlib
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy import stats
# scipy frozen distribution should be provided
from scipy.stats._distn_infrastructure import rv_continuous_frozen
from tqdm import tqdm

from ..acquisition_scheme import AcquisitionScheme
from ..tissue_model import TissueModel
from ..utils.IO import HiddenPrints, save_pickle


class MonteCarloSimulation:
    _result = None

    def __init__(self, scheme: AcquisitionScheme, model: TissueModel, noise_distribution: rv_continuous_frozen,
                 n_sim: int, fit_options: dict = None, random_state: Optional[int] = None, rician = False):
        """
        Handles the running and saving of a monte carlo simulation. Has setters for relevant parameters such that object
        can be reused for simulation with a different control parameter.

        :param scheme: The AcquisitionScheme with which we generate signal
        :param model: The TissueModel with which we generate signal AND that is used for fitting
        :param noise_distribution: The noise distribution from which we sample noise for every measurement
        :param n_sim: Number of fit repetitions
        :param random_state: Optional seed for reproducible noise draws across simulations
        """
        self._scheme = scheme
        self._model = model
        self._n_sim = n_sim
        self._noise_distribution = noise_distribution
        self._random_state = random_state
        self._rician = rician
        if fit_options is None:
            self._fit_options = {}
        else:
            self._fit_options = fit_options

    def __str__(self) -> str:
        firstline = "Initialized MonteCarloSimulation with scheme for signal generation:\n"
        schemestr = self._scheme.__str__() + "\n"
        secondline = "Fitting tissuemodel: \n "
        modelstr = self._model.__str__() + "\n"

        distname = self._noise_distribution.dist.name
        pars = self._noise_distribution.kwds
        thirdline = f"Generating noise according to a {distname} distribution with parameters {pars}"
        return firstline + schemestr + secondline + modelstr + thirdline

    def set_noise_distribution(self, noise_distribution: stats.rv_continuous) -> None:
        self._noise_distribution = noise_distribution

    def set_fitting_options(self, fit_options: dict) -> None:
        """
        See the fit options of the tissuemodel that is in use.

        :param fit_options: Dictionary of fit options compatible with fitting routine of tissuemodel
        """
        self._fit_options = fit_options

    def set_scheme(self, scheme: AcquisitionScheme) -> None:
        self._scheme = scheme

    def set_model(self, model: TissueModel) -> None:
        self._model = model

    def set_n_sim(self, n_sim: int) -> None:
        self._n_sim = n_sim

    def run(self) -> pd.DataFrame:
        """
        Performs MonteCarlo simulation after class initialization

        :return: DataFrame with MonteCarlo simulations results
        """
        n_sim = self._n_sim
        # Setting up the noise sampler
        sampler = self._noise_distribution

        # Generating the unnoisy signal
        signal = self._model(self._scheme)

        result = []

        # Create the random generator once, outside the loop (None gives unseeded draws)
        if self._random_state is not None and not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(self._random_state)
        rng = getattr(self, "_rng", None) if self._random_state is not None else None

        for _ in tqdm(range(n_sim), desc=f"Starting Monte Carlo with {n_sim} simulations"):
            if self._rician:
                # Rician (magnitude) noise: Gaussian noise on the real and imaginary
                # channels, then take the magnitude. The scale of the noise distribution
                # is the sigma of each channel.
                noise_real = sampler.rvs(size=len(signal), random_state=rng)
                noise_imag = sampler.rvs(size=len(signal), random_state=rng)
                signal_bar = np.sqrt((signal + noise_real) ** 2 + noise_imag ** 2)
            else:
                # Additive noise drawn from the given distribution
                noise_level = sampler.rvs(size=len(signal), random_state=rng)
                signal_bar = signal + noise_level

            # Fit the tissuemodel to the noisy data and save resulting parameters
            # (hiding useless print statements)
            with HiddenPrints():
                model_fitted = self._model.fit(self._scheme, signal_bar, **self._fit_options)

            parameter_dict = model_fitted.fitted_parameters
            # storing only information of interest namely the parameter values
            result.append(parameter_dict)
            
        self._result = pd.DataFrame(result).astype('float64')
        return self._result

    @property
    def result(self):
        return self._result

    def save(self, result_path: Union[pathlib.Path, str]) -> None:
        """
        Saves the result of the MonteCarlo simulation

        :param result_path: directory for simulation saving
        """
        if self.result is None:
            raise RuntimeError("You cannot save a simulation that has not been run yet.")

        save_pickle(self.result, result_path)
