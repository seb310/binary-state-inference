"""Numerical integration of neighbourhood-resolved AME systems."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from bsinference.ame.equations import ame_rhs
from bsinference.ame.models import BinaryStateDynamics
from bsinference.ame.state import AMEStateLayout


@dataclass(frozen=True)
class AMETrajectory:
    """
    Deterministic neighbourhood-resolved AME trajectory.

    Attributes
    ----------
    times : NDArray[np.float64]
        Evaluation times, with shape ``(n_times,)``.
    state_0 : NDArray[np.float64]
        State-0 conditional probabilities, with shape
        ``(n_times, n_states)``.
    state_1 : NDArray[np.float64]
        State-1 conditional probabilities, with shape
        ``(n_times, n_states)``.
    """

    times: NDArray[np.float64]
    state_0: NDArray[np.float64]
    state_1: NDArray[np.float64]

    # Validation checks.
    def __post_init__(self) -> None:
        """Validate the trajectory array dimensions and values."""
        if self.times.ndim != 1:
            raise ValueError("times must be one-dimensional.")

        if len(self.times) == 0:
            raise ValueError("times cannot be empty.")

        if self.state_0.ndim != 2:
            raise ValueError("state_0 must be two-dimensional.")

        if self.state_1.ndim != 2:
            raise ValueError("state_1 must be two-dimensional.")

        if self.state_0.shape != self.state_1.shape:
            raise ValueError("state_0 and state_1 must have equal shapes.")

        if self.state_0.shape[0] != len(self.times):
            raise ValueError(
                "The first state-array dimension must equal the number of times."
            )

        if not np.all(np.isfinite(self.times)):
            raise ValueError("times must contain only finite values.")

        if not np.all(np.isfinite(self.state_0)):
            raise ValueError("state_0 must contain only finite values.")

        if not np.all(np.isfinite(self.state_1)):
            raise ValueError("state_1 must contain only finite values.")

        if np.any(np.diff(self.times) <= 0.0):
            raise ValueError("times must be strictly increasing.")

        if self.state_0.shape[1] == 0:
            raise ValueError("state arrays must contain at least one AME state.")


def solve_ame(
    layout: AMEStateLayout,
    dynamics: BinaryStateDynamics,
    initial_state_0: NDArray[np.float64],
    initial_state_1: NDArray[np.float64],
    times: NDArray[np.float64],
    *,
    method: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> AMETrajectory:
    """
    Integrate a neighbourhood-resolved AME system over a specified time grid.

    The initial state is supplied as separate conditional-probability vectors for
    nodes in states 0 and 1. Each vector follows the ``(k, m)`` ordering defined
    by ``layout``. The vectors are concatenated internally and integrated using
    ``scipy.integrate.solve_ivp``.

    Parameters
    ----------
    layout : AMEStateLayout
        The layout defining the represented ``(k, m)`` classes and their array
        indices.
    dynamics : BinaryStateDynamics
        The binary-state dynamics model used to calculate the forward and reverse
        node-transition rates.
    initial_state_0 : NDArray[np.float64]
        Initial conditional probabilities for nodes in state 0, with shape
        ``(layout.n_states,)``.
    initial_state_1 : NDArray[np.float64]
        Initial conditional probabilities for nodes in state 1, with shape
        ``(layout.n_states,)``.
    times : NDArray[np.float64]
        Strictly increasing times at which the solution is requested, with shape
        ``(n_times,)``. At least two times must be supplied.
    method : str, optional
        Integration method passed to ``scipy.integrate.solve_ivp``. The default
        is ``"RK45"``.
    rtol : float, optional
        Relative integration tolerance. It must be positive and finite. The
        default is ``1e-8``.
    atol : float, optional
        Absolute integration tolerance. It must be positive and finite. The
        default is ``1e-10``.

    Returns
    -------
    AMETrajectory
        The requested evaluation times and the integrated state-0 and state-1
        conditional probabilities. Both state arrays have shape
        ``(n_times, layout.n_states)``.

    Raises
    ------
    ValueError
        If either initial-state array has the wrong shape, contains non-finite or
        negative values, or if the combined conditional probabilities do not sum
        to one for every represented degree. Also raised if ``times`` is not a
        finite, one-dimensional, strictly increasing array containing at least two
        values, or if either solver tolerance is not positive and finite.
    RuntimeError
        If the numerical integration fails.

    Notes
    -----
    For every represented degree ``k``, the initial conditional probabilities
    must satisfy

    ``sum_m [state_0(k, m) + state_1(k, m)] = 1``.

    The returned arrays use time as their first axis, whereas ``solve_ivp``
    internally stores time along its second axis.
    """
    # Validate initial state shapes
    expected_shape = (layout.n_states,)

    if initial_state_0.shape != expected_shape:
        raise ValueError(f"initial_state_0 must have shape {expected_shape}.")
    if initial_state_1.shape != expected_shape:
        raise ValueError(f"initial_state_1 must have shape {expected_shape}.")

    # Validate finiteness
    if not np.all(np.isfinite(initial_state_0)):
        raise ValueError("initial_state_0 must contain only finite values.")
    if not np.all(np.isfinite(initial_state_1)):
        raise ValueError("initial_state_1 must contain only finite values.")

    # Validate initial probabilities
    if np.any(initial_state_0 < 0.0):
        raise ValueError("initial_state_0 must be non-negative.")
    if np.any(initial_state_1 < 0.0):
        raise ValueError("initial_state_1 must be non-negative.")

    # Validate per-degree normalization
    for degree in layout.distribution.degrees:
        degree_mask = layout.degrees == degree
        total = np.sum(initial_state_0[degree_mask] + initial_state_1[degree_mask])
        if not np.isclose(total, 1.0):
            raise ValueError(
                f"Initial probabilities for degree {degree} must sum to 1."
            )

    # Validate time-grid
    if times.ndim != 1:
        raise ValueError("times must be one-dimensional.")
    if len(times) < 2:
        raise ValueError("times must contain at least two values.")
    if not np.all(np.isfinite(times)):
        raise ValueError("times must contain only finite values.")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be strictly increasing.")

    # Validate solver tolerances
    if not np.isfinite(rtol) or rtol <= 0.0:
        raise ValueError("rtol must be positive and finite.")
    if not np.isfinite(atol) or atol <= 0.0:
        raise ValueError("atol must be positive and finite.")

    # Construct initial state
    initial_state = np.concatenate([initial_state_0, initial_state_1])

    # Run solver
    solution = solve_ivp(
        fun=ame_rhs,
        t_span=(float(times[0]), float(times[-1])),
        y0=initial_state,
        t_eval=times,
        args=(layout, dynamics),
        method=method,
        rtol=rtol,
        atol=atol,
    )

    # Check solver status
    if not solution.success:
        raise RuntimeError(f"AME integration failed: {solution.message}")

    # Re-arrange output shape to (n_times, layout.n_states)
    n = layout.n_states
    state_0 = solution.y[:n, :].T
    state_1 = solution.y[n:, :].T

    return AMETrajectory(
        times=np.asarray(solution.t, dtype=np.float64),
        state_0=np.asarray(state_0, dtype=np.float64),
        state_1=np.asarray(state_1, dtype=np.float64),
    )
