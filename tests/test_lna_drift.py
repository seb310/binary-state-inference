"""Tests for the reduced SIS deterministic drift."""

import numpy as np

from bsinference.ame.models import SISDynamics
from bsinference.lna.drift import sis_reduced_drift


def test_sis_reduced_drift_at_interior_state() -> None:
    """Test the reduced drift against a hand-calculated interior result."""
    state = np.array([0.6, 0.4, 1.2], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.25)

    actual = sis_reduced_drift(
        state,
        dynamics,
        mean_degree=4.0,
        kappa_s2=0.75,
    )

    expected = np.array([-0.1, 0.4, -0.4], dtype=np.float64)

    assert actual.shape == (3,)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected)


def test_sis_reduced_drift_with_infection_only() -> None:
    """Test the infection contribution with the recovery rate set to zero."""
    state = np.array([0.6, 0.4, 1.2], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.0)

    actual = sis_reduced_drift(
        state,
        dynamics,
        mean_degree=4.0,
        kappa_s2=0.75,
    )

    np.testing.assert_allclose(actual, [-0.2, 0.0, -0.6])


def test_sis_reduced_drift_with_recovery_only() -> None:
    """Test the recovery contribution with the infection rate set to zero."""
    state = np.array([0.6, 0.4, 1.2], dtype=np.float64)
    dynamics = SISDynamics(beta=0.0, gamma=0.25)

    actual = sis_reduced_drift(
        state,
        dynamics,
        mean_degree=4.0,
        kappa_s2=0.75,
    )

    np.testing.assert_allclose(actual, [0.1, 0.4, 0.2])


def test_sis_reduced_drift_at_all_infected_boundary() -> None:
    """Test finite recovery drift when no susceptible nodes remain."""
    state = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.25)

    actual = sis_reduced_drift(
        state,
        dynamics,
        mean_degree=4.0,
        kappa_s2=0.75,
    )

    np.testing.assert_allclose(actual, [0.25, 1.0, 0.0])
    assert np.all(np.isfinite(actual))


def test_sis_reduced_drift_with_zero_rates() -> None:
    """Test that zero infection and recovery rates give zero drift."""
    state = np.array([0.6, 0.4, 1.2], dtype=np.float64)
    dynamics = SISDynamics(beta=0.0, gamma=0.0)

    actual = sis_reduced_drift(
        state,
        dynamics,
        mean_degree=4.0,
        kappa_s2=0.75,
    )

    np.testing.assert_array_equal(actual, np.zeros(3))
