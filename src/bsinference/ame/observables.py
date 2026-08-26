"""Code that computes the reduced-state observables for the AME model."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.solver import AMETrajectory
from bsinference.ame.state import AMEStateLayout


@dataclass(frozen=True)
class ReducedAMETrajectory:
    """
    Reduced deterministic trajectory derived from the full AME state.

    Attributes
    ----------
    times : NDArray[np.float64]
        Evaluation times, with shape ``(n_times,)``.
    susceptible : NDArray[np.float64]
        Susceptible-node fraction phi_S(t).
    susceptible_infected : NDArray[np.float64]
        Density of susceptible-infected edges phi_SI(t).
    susceptible_susceptible : NDArray[np.float64]
        Density of susceptible-susceptible half-edges phi_SS(t).

    Properties
    ----------
    state : NDArray[np.float64]
        Return the reduced trajectory in (S, SI, SS) order.

    Notes
    -----
    The reduction interprets state 0 as susceptible and state 1 as infected,
    following the SIS convention.
    """

    times: NDArray[np.float64]
    susceptible: NDArray[np.float64]
    susceptible_infected: NDArray[np.float64]
    susceptible_susceptible: NDArray[np.float64]

    @property
    def state(self) -> NDArray[np.float64]:
        """
        Return the reduced trajectory in (S, SI, SS) order.

        Returns
        -------
        NDArray[np.float64]
            Reduced state matrix with shape ``(n_times, 3)``.
        """
        return np.column_stack(
            [
                self.susceptible,
                self.susceptible_infected,
                self.susceptible_susceptible,
            ]
        )


def reduce_ame_trajectory(
    trajectory: AMETrajectory,
    layout: AMEStateLayout,
) -> ReducedAMETrajectory:
    """
    Project a neighbourhood-resolved AME trajectory onto (S, SI, SS).

    Parameters
    ----------
    trajectory : AMETrajectory
        The full AME trajectory to reduce.
    layout : AMEStateLayout
        The layout of the AME state space.

    Returns
    -------
    ReducedAMETrajectory
        The reduced trajectory containing the observables (S, SI, SS).

    Notes
    -----
    The reduction interprets state 0 as susceptible and state 1 as infected,
    following the SIS convention.
    """
    # Validation checks
    expected_n_states = layout.n_states

    if trajectory.state_0.shape[1] != expected_n_states:
        raise ValueError(
            "trajectory state arrays must have "
            f"{expected_n_states} columns for the supplied layout."
        )

    # Compute the vector P(k) * s_{k,m}
    weighted_state_0 = trajectory.state_0 * layout.degree_weights[np.newaxis, :]

    # Compute \phi_S = \sum_{k,m} P(k) * s_{k,m}
    susceptible = np.sum(weighted_state_0, axis=1)

    # Compute \phi_{[SI]} = \sum_{k,m} P(k) * m * s_{k,m}
    susceptible_infected = np.sum(
        weighted_state_0 * layout.infected_neighbours[np.newaxis, :],
        axis=1,
    )

    # Compute \phi_{[SS]} = \sum_{k,m} P(k) * (k - m) * s_{k,m}
    susceptible_susceptible = np.sum(
        weighted_state_0 * layout.susceptible_neighbours[np.newaxis, :],
        axis=1,
    )

    return ReducedAMETrajectory(
        times=trajectory.times,
        susceptible=susceptible,
        susceptible_infected=susceptible_infected,
        susceptible_susceptible=susceptible_susceptible,
    )
