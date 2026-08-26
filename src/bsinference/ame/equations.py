"""Compute the neighbourhood-resolved AME equations for general binary processes."""

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.closures import effective_neighbour_rates
from bsinference.ame.models import BinaryStateDynamics
from bsinference.ame.state import AMEStateLayout


def ame_rhs(
    t: float,
    state: NDArray[np.float64],
    layout: AMEStateLayout,
    dynamics: BinaryStateDynamics,
) -> NDArray[np.float64]:
    """
    Evaluate the neighbourhood-resolved AME right-hand side.

    Parameters
    ----------
    t : float
        The current time.
    state : NDArray[np.float64]
        The concatenated state vector for nodes in state 0 and state 1 for each (k, m) class.
    layout : AMEStateLayout
        The layout of the neighbourhood-resolved AME states.
    dynamics : BinaryStateDynamics
        The binary-state dynamics model that provides the transition rates.

    Returns
    -------
    NDArray[np.float64]
        The time derivative of the concatenated state vector for nodes in state 0 and state 1.

    Raises
    ------
    ValueError
        If ``state`` is not a finite one-dimensional array of the expected
        shape, or if the transition-rate arrays do not match the AME layout.
    """
    # Validate input state
    if state.ndim != 1:
        raise ValueError("state must be one-dimensional.")

    expected_shape = (2 * layout.n_states,)
    if state.shape != expected_shape:
        raise ValueError(f"state must have shape {expected_shape}.")

    if not np.all(np.isfinite(state)):
        raise ValueError("state must contain only finite values.")

    # Extract state vectors for nodes in state 0 and state 1
    n = layout.n_states
    state_0 = state[:n]
    state_1 = state[n:]

    transition_rates = dynamics.transition_rates(t, layout, state_0, state_1)

    # Validate transition rates
    expected_rate_shape = (layout.n_states,)
    if transition_rates.forward.shape != expected_rate_shape:
        raise ValueError(
            f"forward transition rates must have shape {expected_rate_shape}."
        )
    if transition_rates.reverse.shape != expected_rate_shape:
        raise ValueError(
            f"reverse transition rates must have shape {expected_rate_shape}."
        )

    # Compute effective neighbour transition rates
    effective_rates = effective_neighbour_rates(
        layout, state_0, state_1, transition_rates
    )

    # Within-class node transitions
    dstate_0_dt = (
        -transition_rates.forward * state_0 + transition_rates.reverse * state_1
    )
    dstate_1_dt = (
        transition_rates.forward * state_0 - transition_rates.reverse * state_1
    )

    # Between-class neighbour transitions
    dstate_0_dt -= (
        layout.susceptible_neighbours * effective_rates.forward_around_state_0
        + layout.infected_neighbours * effective_rates.reverse_around_state_0
    ) * state_0
    dstate_1_dt -= (
        layout.susceptible_neighbours * effective_rates.forward_around_state_1
        + layout.infected_neighbours * effective_rates.reverse_around_state_1
    ) * state_1

    # (m - 1) and (m + 1) neighbour transitions
    has_lower = layout.has_lower_m
    has_higher = layout.has_higher_m
    lower_index = layout.lower_m_index[has_lower]
    higher_index = layout.higher_m_index[has_higher]

    dstate_0_dt[has_lower] += (
        effective_rates.forward_around_state_0
        * state_0[lower_index]
        * layout.susceptible_neighbours[lower_index]
    )
    dstate_0_dt[has_higher] += (
        effective_rates.reverse_around_state_0
        * state_0[higher_index]
        * layout.infected_neighbours[higher_index]
    )
    dstate_1_dt[has_lower] += (
        effective_rates.forward_around_state_1
        * state_1[lower_index]
        * layout.susceptible_neighbours[lower_index]
    )
    dstate_1_dt[has_higher] += (
        effective_rates.reverse_around_state_1
        * state_1[higher_index]
        * layout.infected_neighbours[higher_index]
    )

    return np.concatenate([dstate_0_dt, dstate_1_dt])
