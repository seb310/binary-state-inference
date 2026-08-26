"""Binary-state dynamical models for the AME framework."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.state import AMEStateLayout


@dataclass(frozen=True)
class NodeTransitionRates:
    """
    Transition rates for every neighbourhood-resolved AME class (k, m).

    Attributes
    ----------
    forward : NDArray[np.float64]
        The forward (0 -> 1) transition rates F_{k, m}.
    reverse : NDArray[np.float64]
        The reverse (1 -> 0) transition rates R_{k, m}.
    """

    forward: NDArray[np.float64]
    reverse: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.forward.ndim != 1:
            raise ValueError("forward rates must be one-dimensional.")
        if self.reverse.ndim != 1:
            raise ValueError("reverse rates must be one-dimensional.")
        if len(self.forward) != len(self.reverse):
            raise ValueError("forward and reverse rates must have equal lengths.")
        if not np.all(np.isfinite(self.forward)):
            raise ValueError("forward rates must be finite.")
        if not np.all(np.isfinite(self.reverse)):
            raise ValueError("reverse rates must be finite.")
        if np.any(self.forward < 0.0):
            raise ValueError("forward rates must be non-negative.")
        if np.any(self.reverse < 0.0):
            raise ValueError("reverse rates must be non-negative.")


class BinaryStateDynamics(Protocol):
    """
    Protocol for binary-state dynamics.

    This protocol defines the interface that any binary-state dynamics model
    must implement to be compatible with the AME framework.
    """

    def transition_rates(
        self,
        t: float,
        layout: AMEStateLayout,
        state_0: NDArray[np.float64],
        state_1: NDArray[np.float64],
    ) -> NodeTransitionRates:
        """
        Compute the transition rates for every neighbourhood-resolved AME class
        (k, m) at time t.

        Parameters
        ----------
        t : float
            The current time.
        layout : AMEStateLayout
            The AME state layout.
        state_0 : NDArray[np.float64]
            The current state vector for state 0 (e.g., susceptible).
        state_1 : NDArray[np.float64]
            The current state vector for state 1 (e.g., infected).

        Returns
        -------
        NodeTransitionRates
            The forward and reverse transition rates for each (k, m) class.
        """
        ...


@dataclass(frozen=True)
class SISDynamics:
    """
    Markovian SIS dynamics.

    Parameters
    ----------
    beta : float
        Per-edge infection rate.
    gamma : float
        Per-node recovery rate.
    """

    beta: float
    gamma: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.beta) or self.beta < 0.0:
            raise ValueError("beta must be non-negative and finite.")
        if not np.isfinite(self.gamma) or self.gamma < 0.0:
            raise ValueError("gamma must be non-negative and finite.")

    def transition_rates(
        self,
        t: float,
        layout: AMEStateLayout,
        state_0: NDArray[np.float64],
        state_1: NDArray[np.float64],
    ) -> NodeTransitionRates:
        """
        Compute the transition rates for every neighbourhood-resolved AME class
        (k, m) at time t.

        Parameters
        ----------
        t : float
            The current time.
        layout : AMEStateLayout
            The AME state layout.
        state_0 : NDArray[np.float64]
            The current state vector for state 0 (e.g., susceptible).
        state_1 : NDArray[np.float64]
            The current state vector for state 1 (e.g., infected).

        Returns
        -------
        NodeTransitionRates
            The forward and reverse transition rates for each (k, m) class.
        """
        del t, state_0, state_1  # Unused parameters

        forward = np.asarray(
            self.beta * layout.infected_neighbours,
            dtype=np.float64,
        )
        reverse = np.full(
            layout.n_states,
            self.gamma,
            dtype=np.float64,
        )

        return NodeTransitionRates(
            forward=forward,
            reverse=reverse,
        )
