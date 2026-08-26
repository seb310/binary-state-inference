"""Effective neighbour rates for the AME closure."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.models import NodeTransitionRates
from bsinference.ame.state import AMEStateLayout


@dataclass(frozen=True)
class EffectiveNeighbourRates:
    """
    Effective transition rates for neighbours of a focal node according to the
    AME closure.

    Parameters
    ----------
    forward_around_state_0 : float
        Effective forward (0 -> 1) transition rate for neighbours of a focal node in state 0.
    forward_around_state_1 : float
        Effective forward (0 -> 1) transition rate for neighbours of a focal node in state 1.
    reverse_around_state_0 : float
        Effective reverse (1 -> 0) transition rate for neighbours of a focal node in state 0.
    reverse_around_state_1 : float
        Effective reverse (1 -> 0) transition rate for neighbours of a focal node in state 1.
    """

    forward_around_state_0: float
    forward_around_state_1: float
    reverse_around_state_0: float
    reverse_around_state_1: float


def effective_neighbour_rates(
    layout: AMEStateLayout,
    state_0: NDArray[np.float64],
    state_1: NDArray[np.float64],
    transition_rates: NodeTransitionRates,
) -> EffectiveNeighbourRates:
    """
    Compute the effective transition rates for neighbours of a focal node
    according to the AME closure.

    Parameters
    ----------
    layout : AMEStateLayout
        The layout of the neighbourhood-resolved AME states.
    state_0 : NDArray[np.float64]
        The state vector for nodes in state 0 (susceptible) for each (k, m) class.
    state_1 : NDArray[np.float64]
        The state vector for nodes in state 1 (infected) for each (k, m) class.
    transition_rates : NodeTransitionRates
        The forward and reverse transition rates for each (k, m) class.

    Returns
    -------
    EffectiveNeighbourRates
        The effective transition rates for neighbours of a focal node.
    """
    p_k = layout.degree_weights
    m_bar = layout.susceptible_neighbours
    m = layout.infected_neighbours
    F_km = transition_rates.forward
    R_km = transition_rates.reverse

    # Forward transition of a state-0 neighbour around a state-0 focal node
    num = np.sum(p_k * m_bar * state_0 * F_km)
    denom = np.sum(p_k * m_bar * state_0)
    forward_around_state_0 = num / denom if denom > 0 else 0.0

    # Forward transition of a state-0 neighbour around a state-1 focal node
    num = np.sum(p_k * m * state_0 * F_km)
    denom = np.sum(p_k * m * state_0)
    forward_around_state_1 = num / denom if denom > 0 else 0.0

    # Reverse transition of a state-1 neighbour around a state-0 focal node
    num = np.sum(p_k * m_bar * state_1 * R_km)
    denom = np.sum(p_k * m_bar * state_1)
    reverse_around_state_0 = num / denom if denom > 0 else 0.0

    # Reverse transition of a state-1 neighbour around a state-1 focal node
    num = np.sum(p_k * m * state_1 * R_km)
    denom = np.sum(p_k * m * state_1)
    reverse_around_state_1 = num / denom if denom > 0 else 0.0

    return EffectiveNeighbourRates(
        forward_around_state_0=forward_around_state_0,
        forward_around_state_1=forward_around_state_1,
        reverse_around_state_0=reverse_around_state_0,
        reverse_around_state_1=reverse_around_state_1,
    )
