"""Reduced deterministic drift functions for LNA models."""

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.models import SISDynamics


def sis_reduced_drift(
    state: NDArray[np.float64],
    dynamics: SISDynamics,
    *,
    mean_degree: float,
    kappa_s2: float,
) -> NDArray[np.float64]:
    """
    Return the reduced SIS drift in (S, SI, SS) order.

    Parameters
    ----------
    state : NDArray[np.float64]
        The reduced AME state vector of dimension (3,) in (S, SI, SS) order.
    dynamics : SISDynamics
        The SIS dynamical model containing the infection and recovery rates.
    mean_degree : float
        The mean degree of the network.
    kappa_s2 : float
        The second-order susceptible degree factor.

    Returns
    -------
    NDArray[np.float64]
        The reduced SIS drift of dimension (3,) in (S, SI, SS) order.
    """

    # Extract infection and recovery rates.
    beta = dynamics.beta
    gamma = dynamics.gamma

    # Construct necessary quantities from the reduced state.
    phi_s, phi_si, phi_ss = state
    phi_i = 1 - phi_s
    phi_ii = mean_degree - 2 * phi_si - phi_ss

    # Compute guarded ratios to avoid division by zero.
    si_ratio = np.divide(
        phi_si * (phi_ss - phi_si),
        phi_s,
        out=np.zeros_like(phi_s),
        where=phi_s != 0.0,
    )

    ss_ratio = np.divide(
        phi_si * phi_ss,
        phi_s,
        out=np.zeros_like(phi_s),
        where=phi_s != 0.0,
    )

    # Compute the reduced drift
    d_phi_s_dt = -beta * phi_si + gamma * phi_i

    d_phi_si_dt = beta * kappa_s2 * si_ratio - beta * phi_si + gamma * (phi_ii - phi_si)

    d_phi_ss_dt = -2 * beta * kappa_s2 * ss_ratio + 2 * gamma * phi_si

    drift = np.array([d_phi_s_dt, d_phi_si_dt, d_phi_ss_dt], dtype=np.float64)

    return drift
