"""Pointwise reduced Jacobian functions for LNA models."""

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.models import SISDynamics


def _sis_infection_jacobian(
    beta: float,
    kappa_s2: float,
    phi_s: float,
    phi_si: float,
    phi_ss: float,
) -> NDArray[np.float64]:
    """
    Return the pointwise reduced SIS infection Jacobian in (S, SI, SS) order.

    Parameters
    ----------
    beta : float
        The infection rate of the SIS dynamics.
    kappa_s2 : float
        The second-order susceptible degree factor.
    phi_s : float
        The susceptible fraction of the reduced state.
    phi_si : float
        The susceptible-infected edge density of the reduced state.
    phi_ss : float
        The susceptible-susceptible half-edge density of the reduced state.

    Returns
    -------
    NDArray[np.float64]
        The reduced SIS infection Jacobian with shape (3, 3) in (S, SI, SS) order.
    """
    infection_jacobian = np.zeros((3, 3), dtype=np.float64)

    # Impose boundary conditions when there are no susceptible nodes.
    if phi_s == 0.0:
        return infection_jacobian

    # Compute ratios. Division by zero is guarded by the phi_s == 0.0 check above.
    si_s_ratio = phi_si * (phi_ss - phi_si) / phi_s**2
    si_si_ratio = (phi_ss - 2 * phi_si) / phi_s
    si_ss_ratio = phi_si / phi_s
    ss_s_ratio = phi_si * phi_ss / phi_s**2
    ss_si_ratio = phi_ss / phi_s

    # S-row terms.
    infection_jacobian[0, 1] = -beta

    # SI-row terms.
    infection_jacobian[1, 0] = -beta * kappa_s2 * si_s_ratio
    infection_jacobian[1, 1] = beta * kappa_s2 * si_si_ratio - beta
    infection_jacobian[1, 2] = beta * kappa_s2 * si_ss_ratio

    # SS-row terms.
    infection_jacobian[2, 0] = 2 * beta * kappa_s2 * ss_s_ratio
    infection_jacobian[2, 1] = -2 * beta * kappa_s2 * ss_si_ratio
    infection_jacobian[2, 2] = -2 * beta * kappa_s2 * si_ss_ratio

    return infection_jacobian


def _sis_recovery_jacobian(gamma: float) -> NDArray[np.float64]:
    """
    Return the pointwise reduced SIS recovery Jacobian in (S, SI, SS) order.

    Parameters
    ----------
    gamma : float
        The recovery rate of the SIS dynamics.

    Returns
    -------
    NDArray[np.float64]
        The reduced SIS recovery Jacobian with shape (3, 3) in (S, SI, SS) order.
    """
    recovery_jacobian = np.zeros((3, 3), dtype=np.float64)

    # S-row terms.
    recovery_jacobian[0, 0] = -gamma

    # SI-row terms.
    recovery_jacobian[1, 1] = -3 * gamma
    recovery_jacobian[1, 2] = -gamma

    # SS-row terms.
    recovery_jacobian[2, 1] = 2 * gamma

    return recovery_jacobian


def sis_reduced_jacobian(
    state: NDArray[np.float64],
    dynamics: SISDynamics,
    *,
    kappa_s2: float,
) -> NDArray[np.float64]:
    """
    Return the pointwise reduced SIS Jacobian in (S, SI, SS) order.

    Parameters
    ----------
    state : NDArray[np.float64]
        The reduced AME state vector with shape (3,) in (S, SI, SS) order.
    dynamics : SISDynamics
        The SIS dynamical model containing the infection and recovery rates.
    kappa_s2 : float
        The second-order susceptible degree factor.

    Returns
    -------
    NDArray[np.float64]
        The reduced SIS Jacobian with shape (3, 3) in (S, SI, SS) order.
    """
    # Extract infection and recovery rates.
    beta = dynamics.beta
    gamma = dynamics.gamma

    # Define quantities of interest.
    phi_s, phi_si, phi_ss = state

    # Compute infection and recovery terms.
    infection_jacobian = _sis_infection_jacobian(
        beta=beta,
        kappa_s2=kappa_s2,
        phi_s=phi_s,
        phi_si=phi_si,
        phi_ss=phi_ss,
    )
    recovery_jacobian = _sis_recovery_jacobian(gamma=gamma)

    return infection_jacobian + recovery_jacobian
