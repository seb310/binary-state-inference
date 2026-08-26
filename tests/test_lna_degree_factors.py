"""Tests for AME-derived SIS degree factors."""

import numpy as np
import pytest

from bsinference.ame.degree_distributions import DegreeDistribution
from bsinference.ame.solver import AMETrajectory
from bsinference.ame.state import AMEStateLayout
from bsinference.lna.degree_factors import (
    SISDegreeFactorTrajectory,
    _factorial_moments,
    compute_sis_degree_factors,
)


def test_factorial_moments_with_non_contiguous_degree_support() -> None:
    """Test hand-calculated moments across times and non-contiguous degrees."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.25, 0.75]),
    )
    layout = AMEStateLayout(distribution)

    state_trajectory = np.array(
        [
            [0.6, 0.2, 0.1, 0.2, 0.3, 0.0],
            [0.1, 0.3, 0.05, 0.05, 0.05, 0.05],
        ],
        dtype=np.float64,
    )

    actual = _factorial_moments(
        state_trajectory,
        layout,
        max_order=3,
    )

    expected = np.array(
        [
            [0.65, 1.55, 2.70, 2.70],
            [0.25, 0.55, 0.90, 0.90],
        ],
        dtype=np.float64,
    )

    assert actual.shape == (2, 4)
    np.testing.assert_allclose(actual, expected)


def test_compute_sis_degree_factors_on_k_regular_graph() -> None:
    """
    Test that compute_sis_degree_factors() returns the correct analytically
    computed results on a 4-regular graph.
    """
    distribution = DegreeDistribution(
        degrees=np.array([4]),
        probabilities=np.array([1.0]),
    )
    layout = AMEStateLayout(distribution)

    # Build trajectory.
    times = np.array([0.0, 1.0])
    state_0 = np.array(
        [
            [0.1, 0.2, 0.1, 0.0, 0.0],  # total susceptible mass 0.4
            [0.0, 0.1, 0.2, 0.3, 0.1],  # total susceptible mass 0.7
        ],
        dtype=np.float64,
    )

    state_1 = np.array(
        [
            [0.0, 0.1, 0.2, 0.2, 0.1],  # total infected mass 0.6
            [0.1, 0.1, 0.05, 0.05, 0.0],  # total infected mass 0.3
        ],
        dtype=np.float64,
    )
    trajectory = AMETrajectory(
        times=times,
        state_0=state_0,
        state_1=state_1,
    )

    # Compute degree factors.
    degree_factors = compute_sis_degree_factors(
        trajectory=trajectory,
        layout=layout,
    )

    # Validate against analytical results.
    np.testing.assert_allclose(degree_factors.kappa_s2, [3 / 4, 3 / 4])
    np.testing.assert_allclose(degree_factors.kappa_s3, [3 / 8, 3 / 8])
    np.testing.assert_allclose(degree_factors.kappa_i2, [3 / 4, 3 / 4])

    # Check that times are preserved.
    np.testing.assert_array_equal(degree_factors.times, trajectory.times)


def test_sis_degree_factors_at_absent_population_boundaries() -> None:
    """Test that SIS degree factors are computed correctly at population boundaries."""
    distribution = DegreeDistribution(
        degrees=np.array([4]),
        probabilities=np.array([1.0]),
    )
    layout = AMEStateLayout(distribution)

    # Build trajectory.
    times = np.array([0.0, 1.0])
    state_0 = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],  # no susceptible nodes
            [1.0, 0.0, 0.0, 0.0, 0.0],  # all nodes susceptible, m = 0
        ],
        dtype=np.float64,
    )

    state_1 = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 1.0],  # all nodes infected, m = k
            [0.0, 0.0, 0.0, 0.0, 0.0],  # no infected nodes
        ],
        dtype=np.float64,
    )

    trajectory = AMETrajectory(
        times=times,
        state_0=state_0,
        state_1=state_1,
    )

    degree_factors = compute_sis_degree_factors(
        trajectory=trajectory,
        layout=layout,
    )

    # Validate against expected values
    np.testing.assert_allclose(degree_factors.kappa_s2, [0.0, 3.0 / 4.0])
    np.testing.assert_allclose(degree_factors.kappa_s3, [0.0, 3.0 / 8.0])
    np.testing.assert_allclose(degree_factors.kappa_i2, [3.0 / 4.0, 0.0])

    # Check all values are finite
    assert np.all(np.isfinite(degree_factors.kappa_s2))
    assert np.all(np.isfinite(degree_factors.kappa_s3))
    assert np.all(np.isfinite(degree_factors.kappa_i2))


def test_sis_degree_factors_on_degree_zero_graph() -> None:
    """Test zero factors when both populations have zero total degree."""
    distribution = DegreeDistribution(
        degrees=np.array([0]),
        probabilities=np.array([1.0]),
    )
    layout = AMEStateLayout(distribution)
    trajectory = AMETrajectory(
        times=np.array([0.0]),
        state_0=np.array([[0.4]]),
        state_1=np.array([[0.6]]),
    )

    degree_factors = compute_sis_degree_factors(
        trajectory=trajectory,
        layout=layout,
    )

    np.testing.assert_array_equal(degree_factors.kappa_s2, [0.0])
    np.testing.assert_array_equal(degree_factors.kappa_s3, [0.0])
    np.testing.assert_array_equal(degree_factors.kappa_i2, [0.0])


def test_compute_sis_degree_factors_rejects_incompatible_layout() -> None:
    """Test that trajectory columns must match the supplied layout."""
    trajectory = AMETrajectory(
        times=np.array([0.0]),
        state_0=np.array([[0.4]]),
        state_1=np.array([[0.6]]),
    )
    incompatible_layout = AMEStateLayout(
        DegreeDistribution(
            degrees=np.array([1]),
            probabilities=np.array([1.0]),
        )
    )

    with pytest.raises(ValueError, match="columns for the supplied layout"):
        compute_sis_degree_factors(
            trajectory=trajectory,
            layout=incompatible_layout,
        )


def test_factorial_moments_rejects_negative_order() -> None:
    """Test that factorial-moment order cannot be negative."""
    layout = AMEStateLayout(
        DegreeDistribution(
            degrees=np.array([0]),
            probabilities=np.array([1.0]),
        )
    )

    with pytest.raises(ValueError, match="non-negative"):
        _factorial_moments(
            np.array([[1.0]]),
            layout,
            max_order=-1,
        )


@pytest.mark.parametrize(
    ("times", "match"),
    [
        (np.array([[0.0]]), "times must be one-dimensional"),
        (np.array([]), "times cannot be empty"),
        (np.array([0.0, np.nan]), "times must contain only finite values"),
        (np.array([1.0, 0.0]), "times must be strictly increasing"),
    ],
)
def test_degree_factor_trajectory_rejects_invalid_times(
    times: np.ndarray,
    match: str,
) -> None:
    """Test validation of degree-factor trajectory times."""
    factors = np.ones(len(times))

    with pytest.raises(ValueError, match=match):
        SISDegreeFactorTrajectory(
            times=times,
            kappa_s2=factors,
            kappa_s3=factors,
            kappa_i2=factors,
        )


@pytest.mark.parametrize(
    ("factor_name", "factor", "match"),
    [
        ("kappa_s2", np.ones((2, 1)), "kappa_s2 must be one-dimensional"),
        ("kappa_s3", np.ones(1), "kappa_s3 must have the same length as times"),
        (
            "kappa_i2",
            np.array([1.0, np.nan]),
            "kappa_i2 must contain only finite values",
        ),
        (
            "kappa_s2",
            np.array([1.0, -0.1]),
            "kappa_s2 must contain only non-negative values",
        ),
    ],
)
def test_degree_factor_trajectory_rejects_invalid_factors(
    factor_name: str,
    factor: np.ndarray,
    match: str,
) -> None:
    """Test validation of degree-factor arrays."""
    factors = {
        "kappa_s2": np.ones(2),
        "kappa_s3": np.ones(2),
        "kappa_i2": np.ones(2),
    }
    factors[factor_name] = factor

    with pytest.raises(ValueError, match=match):
        SISDegreeFactorTrajectory(
            times=np.array([0.0, 1.0]),
            **factors,
        )
