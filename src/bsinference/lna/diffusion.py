"""Pointwise reduced diffusion functions for LNA models."""

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.models import SISDynamics


def _sis_infection_diffusion(
    beta: float,
    kappa_s2: float,
    kappa_s3: float,
    phi_s: float,
    phi_si: float,
    phi_ss: float,
) -> NDArray[np.float64]:
    """
    Return the pointwise reduced SIS infection diffusion matrix in (S, SI, SS) order.

    Parameters
    ----------
    beta : float
        The infection rate of the SIS dynamics.
    kappa_s2 : float
        Susceptible-centred wedge factor.
    kappa_s3 : float
        Susceptible-centred 3-star factor.
    phi_s : float
        The fraction of susceptible nodes.
    phi_si : float
        The density of SI edges.
    phi_ss : float
        The density of SS half-edges.

    Returns
    -------
    NDArray[np.float64]
        The reduced SIS infection diffusion matrix with shape (3, 3) in (S, SI, SS) order.
    """
    # Define the infection diffusion matrix.
    infection_diffusion_matrix = np.zeros((3, 3), dtype=np.float64)

    # Impose boundary conditions.
    if phi_s == 0.0:
        return infection_diffusion_matrix

    # Compute ratios
    s_si_ratio = phi_si * (phi_ss - phi_si) / phi_s
    s_ss_ratio = phi_si * phi_ss / phi_s
    si_si_ratio_k3 = phi_si * (phi_ss - phi_si) ** 2 / phi_s**2
    si_si_ratio_k2 = phi_si * (phi_ss - 3 * phi_si) / phi_s
    si_ss_ratio = phi_si * phi_ss * (phi_ss - phi_si) / phi_s**2
    ss_ss_ratio_k2 = phi_si * phi_ss / phi_s
    ss_ss_ratio_k3 = phi_si * phi_ss**2 / phi_s**2

    # S-terms.
    infection_diffusion_matrix[0, 0] = beta * phi_si
    infection_diffusion_matrix[0, 1] = -beta * kappa_s2 * s_si_ratio + beta * phi_si
    infection_diffusion_matrix[0, 2] = 2 * beta * kappa_s2 * s_ss_ratio

    # SI-terms
    infection_diffusion_matrix[1, 1] = (
        beta * kappa_s3 * si_si_ratio_k3
        - beta * kappa_s2 * si_si_ratio_k2
        + beta * phi_si
    )
    infection_diffusion_matrix[1, 2] = -2 * beta * kappa_s3 * si_ss_ratio

    # SS-terms
    infection_diffusion_matrix[2, 2] = (
        4 * beta * (kappa_s2 * ss_ss_ratio_k2 + kappa_s3 * ss_ss_ratio_k3)
    )

    # Symmetrize.
    infection_diffusion_matrix += np.triu(infection_diffusion_matrix, k=1).T

    return infection_diffusion_matrix


def _sis_recovery_diffusion(
    gamma: float,
    mean_degree: float,
    kappa_i2: float,
    phi_s: float,
    phi_si: float,
    phi_ss: float,
) -> NDArray[np.float64]:
    """
    Return the pointwise reduced SIS recovery diffusion matrix in (S, SI, SS) order.

    Parameters
    ----------
    gamma : float
        The recovery rate of the SIS dynamics.
    mean_degree : float
        The mean degree of the network.
    kappa_i2 : float
        Infected-centred wedge factor.
    phi_s : float
        The fraction of susceptible nodes.
    phi_si : float
        The density of SI edges.
    phi_ss : float
        The density of SS half-edges.

    Returns
    -------
    NDArray[np.float64]
        The reduced SIS recovery diffusion matrix with shape (3, 3) in (S, SI, SS) order.
    """
    # Define the recovery diffusion matrix.
    recovery_diffusion_matrix = np.zeros((3, 3), dtype=np.float64)

    # Construct additional quantities.
    phi_i = 1 - phi_s
    phi_ii = mean_degree - 2 * phi_si - phi_ss

    # Impose boundary conditions.
    if phi_i == 0.0:
        return recovery_diffusion_matrix

    # Compute ratios.
    si_si_ratio = (phi_ii - phi_si) ** 2 / phi_i
    si_ss_ratio = phi_si * (phi_ii - phi_si) / phi_i
    ss_ss_ratio = phi_si / phi_i

    # S-terms.
    recovery_diffusion_matrix[0, 0] = gamma * phi_i
    recovery_diffusion_matrix[0, 1] = gamma * (phi_ii - phi_si)
    recovery_diffusion_matrix[0, 2] = 2 * gamma * phi_si

    # SI-terms.
    recovery_diffusion_matrix[1, 1] = gamma * kappa_i2 * si_si_ratio + gamma * (
        phi_ii + phi_si
    )
    recovery_diffusion_matrix[1, 2] = (
        2 * gamma * kappa_i2 * si_ss_ratio - 2 * gamma * phi_si
    )

    # SS-terms.
    recovery_diffusion_matrix[2, 2] = 4 * gamma * phi_si * (1 + kappa_i2 * ss_ss_ratio)

    # Symmetrize.
    recovery_diffusion_matrix += np.triu(recovery_diffusion_matrix, k=1).T

    return recovery_diffusion_matrix


def sis_reduced_diffusion(
    state: NDArray[np.float64],
    dynamics: SISDynamics,
    *,
    mean_degree: float,
    kappa_s2: float,
    kappa_s3: float,
    kappa_i2: float,
) -> NDArray[np.float64]:
    """
    Return the pointwise reduced SIS diffusion matrix in (S, SI, SS) order.

    Parameters
    ----------
    state : NDArray[np.float64]
        The reduced AME state vector with shape (3,) in (S, SI, SS) order.
    dynamics : SISDynamics
        The SIS dynamics object containing the infection and recovery rates.
    mean_degree : float
        The mean degree of the network.
    kappa_s2 : float
        Susceptible-centred wedge factor.
    kappa_s3 : float
        Susceptible-centred 3-star factor.
    kappa_i2 : float
        Infected-centred wedge factor.

    Returns
    -------
    NDArray[np.float64]
        The reduced SIS diffusion matrix with shape (3, 3) in (S, SI, SS) order.
    """
    # Extract infection and recovery rates.
    beta = dynamics.beta
    gamma = dynamics.gamma

    # Define quantities of interest
    phi_s, phi_si, phi_ss = state

    # Compute infection and recovery terms
    infection_diffusion = _sis_infection_diffusion(
        beta=beta,
        kappa_s2=kappa_s2,
        kappa_s3=kappa_s3,
        phi_s=phi_s,
        phi_si=phi_si,
        phi_ss=phi_ss,
    )
    recovery_diffusion = _sis_recovery_diffusion(
        gamma=gamma,
        mean_degree=mean_degree,
        kappa_i2=kappa_i2,
        phi_s=phi_s,
        phi_si=phi_si,
        phi_ss=phi_ss,
    )

    return infection_diffusion + recovery_diffusion
