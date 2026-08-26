"""Tests for reduced-LNA initial covariance construction."""

import numpy as np
import pytest
from numpy.typing import NDArray

from bsinference.lna.initial_covariance import (
    empirical_initial_covariance,
    zero_initial_covariance,
)


def test_zero_initial_covariance_uses_default_reduced_dimension() -> None:
    """Test deterministic initialisation in the binary reduced space."""
    covariance = zero_initial_covariance()

    np.testing.assert_array_equal(covariance, np.zeros((3, 3)))
    assert covariance.dtype == np.float64


def test_zero_initial_covariance_accepts_numpy_integer_dimension() -> None:
    """Test construction for an explicitly supplied NumPy integer dimension."""
    covariance = zero_initial_covariance(np.int64(2))

    np.testing.assert_array_equal(covariance, np.zeros((2, 2)))
    assert covariance.dtype == np.float64


@pytest.mark.parametrize(
    "dimension",
    [0, -1, 1.5, True, np.bool_(False), np.nan],
)
def test_zero_initial_covariance_rejects_invalid_dimension(
    dimension: object,
) -> None:
    """Test that the covariance dimension must be a positive integer."""
    with pytest.raises(ValueError, match="dimension must be a positive integer"):
        zero_initial_covariance(dimension)  # type: ignore[arg-type]


def test_empirical_initial_covariance_matches_hand_calculation() -> None:
    """Test the fluctuation-scale covariance against an analytical fixture."""
    samples = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )

    covariance = empirical_initial_covariance(samples, population_size=10)

    expected = np.array(
        [
            [10.0 / 3.0, -5.0 / 3.0, 0.0],
            [-5.0 / 3.0, 10.0 / 3.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(covariance, expected)


def test_empirical_initial_covariance_scales_with_population_size() -> None:
    """Test the conversion from density covariance to fluctuation covariance."""
    samples = np.array(
        [[0.7, 0.2, 1.4], [0.8, 0.1, 1.2], [0.6, 0.3, 1.5]],
        dtype=np.float64,
    )

    covariance_10 = empirical_initial_covariance(samples, population_size=10)
    covariance_50 = empirical_initial_covariance(samples, population_size=50)

    np.testing.assert_allclose(covariance_50, 5.0 * covariance_10)


def test_empirical_initial_covariance_is_translation_invariant() -> None:
    """Test that a common shift of every density sample leaves covariance unchanged."""
    samples = np.array(
        [[0.7, 0.2, 1.4], [0.8, 0.1, 1.2], [0.6, 0.3, 1.5]],
        dtype=np.float64,
    )
    offset = np.array([1.0, -0.5, 2.0], dtype=np.float64)

    original = empirical_initial_covariance(samples, population_size=100)
    shifted = empirical_initial_covariance(samples + offset, population_size=100)

    np.testing.assert_allclose(shifted, original)


def test_empirical_initial_covariance_of_identical_samples_is_zero() -> None:
    """Test that repeated deterministic samples have zero covariance."""
    samples = np.repeat(
        np.array([[0.8, 0.1, 1.3]], dtype=np.float64),
        repeats=4,
        axis=0,
    )

    covariance = empirical_initial_covariance(samples, population_size=100)

    np.testing.assert_array_equal(covariance, np.zeros((3, 3)))


def test_empirical_initial_covariance_supports_one_state_variable() -> None:
    """Test the permitted one-dimensional reduced-state boundary."""
    samples = np.array([[0.0], [1.0]], dtype=np.float64)

    covariance = empirical_initial_covariance(samples, population_size=4)

    np.testing.assert_allclose(covariance, np.array([[2.0]]))


def test_empirical_initial_covariance_returns_float64_symmetric_psd_matrix() -> None:
    """Test output dtype and covariance-matrix properties."""
    samples = np.array(
        [[0.7, 0.2, 1.4], [0.8, 0.1, 1.2], [0.6, 0.3, 1.5]],
        dtype=np.float32,
    )

    covariance = empirical_initial_covariance(samples, population_size=np.int64(100))

    assert covariance.dtype == np.float64
    np.testing.assert_array_equal(covariance, covariance.T)
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-12


@pytest.mark.parametrize(
    "population_size",
    [0, -1, 1.5, True, np.bool_(False), np.nan],
)
def test_empirical_initial_covariance_rejects_invalid_population_size(
    population_size: object,
) -> None:
    """Test that population size must be a positive integer."""
    samples = np.zeros((2, 3), dtype=np.float64)

    with pytest.raises(ValueError, match="population_size must be a positive integer"):
        empirical_initial_covariance(
            samples,
            population_size,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "samples",
    [
        np.array(0.5),
        np.zeros(3),
        np.zeros((2, 3, 1)),
    ],
)
def test_empirical_initial_covariance_rejects_non_matrix_samples(
    samples: NDArray[np.float64],
) -> None:
    """Test that samples must form a two-dimensional matrix."""
    with pytest.raises(ValueError, match="must be a 2-D array"):
        empirical_initial_covariance(samples, population_size=100)


@pytest.mark.parametrize(
    "samples",
    [
        np.empty((0, 3)),
        np.zeros((1, 3)),
    ],
)
def test_empirical_initial_covariance_requires_two_samples(
    samples: NDArray[np.float64],
) -> None:
    """Test that unbiased covariance requires at least two samples."""
    with pytest.raises(ValueError, match="at least 2 samples"):
        empirical_initial_covariance(samples, population_size=100)


def test_empirical_initial_covariance_requires_a_state_variable() -> None:
    """Test rejection of sample matrices with an empty state axis."""
    samples = np.empty((2, 0), dtype=np.float64)

    with pytest.raises(ValueError, match="at least 1 state variable"):
        empirical_initial_covariance(samples, population_size=100)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_empirical_initial_covariance_rejects_non_finite_samples(
    invalid_value: float,
) -> None:
    """Test rejection of non-finite density samples."""
    samples = np.zeros((2, 3), dtype=np.float64)
    samples[1, 2] = invalid_value

    with pytest.raises(ValueError, match="must contain finite values only"):
        empirical_initial_covariance(samples, population_size=100)
