"""AME-derived factorial moments and degree factors for reduced SIS LNA models."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.solver import AMETrajectory
from bsinference.ame.state import AMEStateLayout


@dataclass(frozen=True)
class SISDegreeFactorTrajectory:
    """Time-aligned degree factors required by the reduced SIS LNA."""

    times: NDArray[np.float64]
    kappa_s2: NDArray[np.float64]
    kappa_s3: NDArray[np.float64]
    kappa_i2: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate trajectory dimensions and values."""
        if self.times.ndim != 1:
            raise ValueError("times must be one-dimensional.")

        if len(self.times) == 0:
            raise ValueError("times cannot be empty.")

        if not np.all(np.isfinite(self.times)):
            raise ValueError("times must contain only finite values.")

        if np.any(np.diff(self.times) <= 0.0):
            raise ValueError("times must be strictly increasing.")

        factors = {
            "kappa_s2": self.kappa_s2,
            "kappa_s3": self.kappa_s3,
            "kappa_i2": self.kappa_i2,
        }
        for name, factor in factors.items():
            if factor.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional.")

            if len(factor) != len(self.times):
                raise ValueError(f"{name} must have the same length as times.")

            if not np.all(np.isfinite(factor)):
                raise ValueError(f"{name} must contain only finite values.")

            if np.any(factor < 0.0):
                raise ValueError(f"{name} must contain only non-negative values.")


def compute_sis_degree_factors(
    trajectory: AMETrajectory,
    layout: AMEStateLayout,
) -> SISDegreeFactorTrajectory:
    """Compute SIS degree factors from an AME trajectory.

    The factors are computed from the susceptible and infected factorial
    degree moments at each sampled time. A factor is set to zero whenever its
    denominator is zero.

    Parameters
    ----------
    trajectory
        AME trajectory containing state_0 and state_1 values.
    layout
        AME state layout.

    Returns
    -------
    SISDegreeFactorTrajectory
        Degree factors for the SIS model.
    """
    # Validate compatibility between the supplied layout and the trajectory.
    if layout.n_states != trajectory.state_0.shape[1]:
        raise ValueError(
            "trajectory state arrays must have "
            f"{layout.n_states} columns for the supplied layout."
        )

    # Compute susceptible moments M_S,0 through M_S,3.
    susceptible_moments = _factorial_moments(
        trajectory.state_0,
        layout,
        max_order=3,
    )
    m_s0, m_s1, m_s2, m_s3 = susceptible_moments.T

    # Compute infected moments M_I,0 through M_I,2.
    infected_moments = _factorial_moments(
        trajectory.state_1,
        layout,
        max_order=2,
    )
    m_i0, m_i1, m_i2 = infected_moments.T

    kappa_s2 = np.divide(
        m_s0 * m_s2,
        m_s1**2,
        out=np.zeros_like(m_s0),
        where=m_s1 != 0.0,
    )
    kappa_s3 = np.divide(
        m_s0**2 * m_s3,
        m_s1**3,
        out=np.zeros_like(m_s0),
        where=m_s1 != 0.0,
    )
    kappa_i2 = np.divide(
        m_i0 * m_i2,
        m_i1**2,
        out=np.zeros_like(m_i0),
        where=m_i1 != 0.0,
    )

    return SISDegreeFactorTrajectory(
        times=trajectory.times,
        kappa_s2=kappa_s2,
        kappa_s3=kappa_s3,
        kappa_i2=kappa_i2,
    )


def _factorial_moments(
    state_trajectory: NDArray[np.float64],
    layout: AMEStateLayout,
    *,
    max_order: int,
) -> NDArray[np.float64]:
    """Compute factorial moments at every sampled time.

    Parameters
    ----------
    state_trajectory
        AME state-0 or state-1 values with shape
        ``(n_times, n_ame_states)``.
    layout
        AME state layout.
    max_order
        Maximum order of factorial moments to compute.

    Returns
    -------
    NDArray[np.float64]
        Factorial moments with shape
        ``(n_times, max_order + 1)``.
    """
    if max_order < 0:
        raise ValueError("max_order must be non-negative.")

    # Compute P(k) * s_{k,m}.
    weighted_state_trajectory = layout.degree_weights * state_trajectory

    # Compute falling factorial terms.
    falling_terms = np.ones((max_order + 1, layout.n_states), dtype=np.float64)
    for r in range(1, max_order + 1):
        falling_terms[r] = falling_terms[r - 1] * (layout.degrees - (r - 1))

    # Compute M(r) = sum_{k,m} P(k) * s_{k,m} * (k)_r for each r and time.
    factorial_moments = weighted_state_trajectory @ falling_terms.T

    return factorial_moments
