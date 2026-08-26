"""Tests for the LNA Jacobian functions."""

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.models import SISDynamics
from bsinference.lna.drift import sis_reduced_drift
from bsinference.lna.jacobian import sis_reduced_jacobian


def test_sis_jacobian_against_hand_calculation() -> None:
    """Test the reduced Jacobian against a hand-calculated result."""
    state = np.array([0.6, 0.4, 1.2], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.25)

    actual = sis_reduced_jacobian(state=state, dynamics=dynamics, kappa_s2=0.75)

    expected = np.array(
        [[-0.25, -0.5, 0.0], [-1.0 / 3.0, -1.0, 0.0], [1.0, -1.0, -0.5]],
        dtype=np.float64,
    )

    assert actual.shape == (3, 3)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected)


def test_sis_jacobian_against_drift_finite_difference() -> None:
    """Test the reduced Jacobian against centred differences of the drift."""
    state = np.array([0.65, 0.35, 1.1], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.25)

    actual = sis_reduced_jacobian(state=state, dynamics=dynamics, kappa_s2=0.8)

    # Compute the drift at perturbed states and approximate the Jacobian using
    # centred finite differences while holding the AME-derived coefficient fixed.
    epsilon = 1e-6
    finite_difference: NDArray[np.float64] = np.zeros((3, 3), dtype=np.float64)

    for i in range(3):
        state_plus = state.copy()
        state_minus = state.copy()
        state_plus[i] += epsilon
        state_minus[i] -= epsilon

        drift_plus = sis_reduced_drift(
            state=state_plus,
            dynamics=dynamics,
            mean_degree=4.0,
            kappa_s2=0.8,
        )
        drift_minus = sis_reduced_drift(
            state=state_minus,
            dynamics=dynamics,
            mean_degree=4.0,
            kappa_s2=0.8,
        )

        finite_difference[:, i] = (drift_plus - drift_minus) / (2.0 * epsilon)

    np.testing.assert_allclose(actual, finite_difference, rtol=1e-7, atol=1e-9)


def test_sis_jacobian_at_all_infected_boundary() -> None:
    """Test the agreed recovery-only Jacobian when no susceptible nodes remain."""
    state = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.25)

    actual = sis_reduced_jacobian(state=state, dynamics=dynamics, kappa_s2=0.75)

    expected = np.array(
        [[-0.25, 0.0, 0.0], [0.0, -0.75, -0.25], [0.0, 0.5, 0.0]],
        dtype=np.float64,
    )

    np.testing.assert_allclose(actual, expected)
    assert np.all(np.isfinite(actual))
