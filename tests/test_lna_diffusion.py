"""Tests for the reduced SIS diffusion matrix."""

import numpy as np

from bsinference.ame.models import SISDynamics
from bsinference.lna.diffusion import sis_reduced_diffusion


def test_sis_reduced_diffusion_with_infection_only() -> None:
    """Test the infection contribution against a hand-calculated matrix."""
    state = np.array([0.75, 0.75, 2.25], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.0)

    actual = sis_reduced_diffusion(
        state=state,
        dynamics=dynamics,
        mean_degree=4.0,
        kappa_s2=0.75,
        kappa_s3=0.375,
        kappa_i2=0.75,
    )

    expected = np.array(
        [
            [0.375, -0.1875, 1.6875],
            [-0.1875, 0.9375, -1.6875],
            [1.6875, -1.6875, 8.4375],
        ],
        dtype=np.float64,
    )

    assert actual.shape == (3, 3)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected)


def test_sis_reduced_diffusion_with_recovery_only() -> None:
    """Test the recovery contribution against a hand-calculated matrix."""
    state = np.array([0.75, 0.75, 2.25], dtype=np.float64)
    dynamics = SISDynamics(beta=0.0, gamma=0.25)

    actual = sis_reduced_diffusion(
        state=state,
        dynamics=dynamics,
        mean_degree=4.0,
        kappa_s2=0.75,
        kappa_s3=0.375,
        kappa_i2=0.75,
    )

    expected = np.array(
        [
            [0.0625, -0.125, 0.375],
            [-0.125, 0.4375, -0.9375],
            [0.375, -0.9375, 2.4375],
        ],
        dtype=np.float64,
    )

    np.testing.assert_allclose(actual, expected)


def test_sis_reduced_diffusion_combines_event_contributions() -> None:
    """Test that total diffusion is the sum of infection and recovery terms."""
    state = np.array([0.75, 0.75, 2.25], dtype=np.float64)
    infection_only = SISDynamics(beta=0.5, gamma=0.0)
    recovery_only = SISDynamics(beta=0.0, gamma=0.25)
    combined = SISDynamics(beta=0.5, gamma=0.25)
    coefficients = {
        "mean_degree": 4.0,
        "kappa_s2": 0.75,
        "kappa_s3": 0.375,
        "kappa_i2": 0.75,
    }

    infection = sis_reduced_diffusion(state, infection_only, **coefficients)
    recovery = sis_reduced_diffusion(state, recovery_only, **coefficients)
    actual = sis_reduced_diffusion(state, combined, **coefficients)

    np.testing.assert_allclose(actual, infection + recovery)
    np.testing.assert_array_equal(actual, actual.T)
    assert np.min(np.linalg.eigvalsh(actual)) >= -1e-12


def test_sis_reduced_diffusion_at_all_infected_boundary() -> None:
    """Test recovery-only diffusion when no susceptible nodes remain."""
    state = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.25)

    actual = sis_reduced_diffusion(
        state=state,
        dynamics=dynamics,
        mean_degree=4.0,
        kappa_s2=0.0,
        kappa_s3=0.0,
        kappa_i2=0.75,
    )

    expected = np.array(
        [[0.25, 1.0, 0.0], [1.0, 4.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )

    np.testing.assert_allclose(actual, expected)
    assert np.all(np.isfinite(actual))


def test_sis_reduced_diffusion_at_all_susceptible_boundary() -> None:
    """Test zero diffusion when no infection or recovery events can occur."""
    state = np.array([1.0, 0.0, 4.0], dtype=np.float64)
    dynamics = SISDynamics(beta=0.5, gamma=0.25)

    actual = sis_reduced_diffusion(
        state=state,
        dynamics=dynamics,
        mean_degree=4.0,
        kappa_s2=0.75,
        kappa_s3=0.375,
        kappa_i2=0.0,
    )

    np.testing.assert_array_equal(actual, np.zeros((3, 3)))
    assert np.all(np.isfinite(actual))
