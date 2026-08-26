"""Tests for LNA covariance trajectories and Lyapunov integration."""

import numpy as np
import pytest
from numpy.typing import NDArray

from bsinference.lna.covariance import (
    LNACovarianceTrajectory,
    lna_covariance_rhs,
    solve_lna_covariance,
)
from bsinference.lna.system import LNASystemTrajectory


def _make_system(
    times: NDArray[np.float64],
    *,
    jacobian: NDArray[np.float64] | None = None,
    diffusion: NDArray[np.float64] | None = None,
) -> LNASystemTrajectory:
    """Construct a valid three-dimensional LNA system trajectory."""
    n_times = len(times)
    if jacobian is None:
        jacobian = np.zeros((n_times, 3, 3), dtype=np.float64)
    if diffusion is None:
        diffusion = np.zeros((n_times, 3, 3), dtype=np.float64)
    return LNASystemTrajectory(
        times=times,
        mean=np.zeros((n_times, 3), dtype=np.float64),
        jacobian=jacobian,
        diffusion=diffusion,
    )


def test_lna_covariance_rhs_matches_hand_calculation() -> None:
    """Test the pointwise Lyapunov right-hand side analytically."""
    covariance = np.array(
        [[1.0, 2.0, 0.0], [2.0, 3.0, 1.0], [0.0, 1.0, 4.0]],
        dtype=np.float64,
    )
    jacobian = np.diag([1.0, 2.0, 3.0])
    diffusion = np.eye(3, dtype=np.float64)

    actual = lna_covariance_rhs(covariance, jacobian, diffusion)

    expected = np.array(
        [[3.0, 6.0, 0.0], [6.0, 13.0, 5.0], [0.0, 5.0, 25.0]],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(actual, expected)


def test_solve_lna_covariance_with_zero_coefficients_is_constant() -> None:
    """Test that zero Jacobian and diffusion preserve the initial covariance."""
    times = np.array([-1.0, 0.25, 2.0], dtype=np.float64)
    system = _make_system(times)
    initial_covariance = np.array(
        [[2.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 3.0]],
        dtype=np.float64,
    )

    result = solve_lna_covariance(system, initial_covariance)

    expected = np.repeat(initial_covariance[np.newaxis, :, :], len(times), axis=0)
    np.testing.assert_array_equal(result.times, times)
    np.testing.assert_allclose(result.covariance, expected)


def test_solve_lna_covariance_with_constant_diffusion_is_linear() -> None:
    """Test the analytic solution for zero Jacobian and constant diffusion."""
    times = np.array([2.0, 2.4, 3.0], dtype=np.float64)
    diffusion_matrix = np.diag([1.0, 2.0, 4.0])
    diffusion = np.repeat(diffusion_matrix[np.newaxis, :, :], len(times), axis=0)
    system = _make_system(times, diffusion=diffusion)
    initial_covariance = np.diag([0.5, 1.0, 1.5])

    result = solve_lna_covariance(system, initial_covariance)

    elapsed = times - times[0]
    expected = (
        initial_covariance[np.newaxis, :, :]
        + elapsed[:, np.newaxis, np.newaxis] * diffusion_matrix
    )
    np.testing.assert_allclose(result.covariance, expected, rtol=1e-7, atol=1e-9)


def test_solve_lna_covariance_linearly_interpolates_diffusion() -> None:
    """Test interpolation using a diffusion with an analytic time integral."""
    times = np.array([1.0, 1.4, 2.0], dtype=np.float64)
    elapsed = times - times[0]
    diffusion_scale = 2.0 + 3.0 * elapsed
    diffusion = diffusion_scale[:, np.newaxis, np.newaxis] * np.eye(3)
    system = _make_system(times, diffusion=diffusion)
    initial_covariance = np.zeros((3, 3), dtype=np.float64)

    result = solve_lna_covariance(system, initial_covariance)

    integrated_scale = 2.0 * elapsed + 1.5 * elapsed**2
    expected = integrated_scale[:, np.newaxis, np.newaxis] * np.eye(3)
    np.testing.assert_allclose(result.covariance, expected, rtol=1e-7, atol=1e-9)


def test_solve_lna_covariance_with_constant_diagonal_jacobian() -> None:
    """Test the analytic homogeneous solution for a diagonal Jacobian."""
    times = np.array([0.5, 0.8, 1.5], dtype=np.float64)
    rates = np.array([-0.5, -1.0, -1.5], dtype=np.float64)
    jacobian_matrix = np.diag(rates)
    jacobian = np.repeat(jacobian_matrix[np.newaxis, :, :], len(times), axis=0)
    system = _make_system(times, jacobian=jacobian)
    initial_diagonal = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    initial_covariance = np.diag(initial_diagonal)

    result = solve_lna_covariance(system, initial_covariance)

    elapsed = times - times[0]
    expected_diagonal = initial_diagonal * np.exp(2.0 * elapsed[:, np.newaxis] * rates)
    expected = np.zeros_like(result.covariance)
    expected[:, np.arange(3), np.arange(3)] = expected_diagonal
    np.testing.assert_allclose(result.covariance, expected, rtol=1e-7, atol=1e-9)


def test_solve_lna_covariance_handles_single_time_point() -> None:
    """Test that a one-point system returns the validated initial covariance."""
    times = np.array([2.5], dtype=np.float64)
    system = _make_system(times)
    initial_covariance = np.diag([1.0, 2.0, 3.0])

    result = solve_lna_covariance(system, initial_covariance)

    np.testing.assert_array_equal(result.times, times)
    np.testing.assert_array_equal(
        result.covariance,
        initial_covariance[np.newaxis, :, :],
    )


def test_lna_covariance_trajectory_accepts_valid_arrays() -> None:
    """Test a valid covariance trajectory with two-dimensional matrices."""
    times = np.array([-1.0, 1.0], dtype=np.float64)
    covariance = np.array(
        [[[1.0, 0.0], [0.0, 2.0]], [[2.0, 0.5], [0.5, 3.0]]],
        dtype=np.float64,
    )

    trajectory = LNACovarianceTrajectory(times=times, covariance=covariance)

    np.testing.assert_array_equal(trajectory.times, times)
    np.testing.assert_array_equal(trajectory.covariance, covariance)


@pytest.mark.parametrize(
    ("times", "match"),
    [
        (np.array(0.0), "one-dimensional"),
        (np.array([[0.0], [1.0]]), "one-dimensional"),
        (np.array([]), "cannot be empty"),
        (np.array([0.0, np.nan]), "must be finite"),
        (np.array([1.0, 0.0]), "strictly increasing"),
        (np.array([0.0, 0.0]), "strictly increasing"),
    ],
)
def test_lna_covariance_trajectory_rejects_invalid_times(
    times: NDArray[np.float64],
    match: str,
) -> None:
    """Test rejection of malformed, empty, or invalid time arrays."""
    n_times = times.shape[0] if times.ndim > 0 else 1
    covariance = np.repeat(np.eye(2)[np.newaxis, :, :], n_times, axis=0)

    with pytest.raises(ValueError, match=match):
        LNACovarianceTrajectory(times=times, covariance=covariance)


@pytest.mark.parametrize(
    ("covariance", "match"),
    [
        (np.eye(2), "three-dimensional"),
        (np.zeros((3, 2, 2)), "first covariance dimension"),
        (np.zeros((2, 2, 3)), "must be square"),
    ],
)
def test_lna_covariance_trajectory_rejects_incorrect_shapes(
    covariance: NDArray[np.float64],
    match: str,
) -> None:
    """Test rejection of malformed covariance trajectory shapes."""
    times = np.array([0.0, 1.0], dtype=np.float64)

    with pytest.raises(ValueError, match=match):
        LNACovarianceTrajectory(times=times, covariance=covariance)


@pytest.mark.parametrize(
    ("covariance", "match"),
    [
        (
            np.array([[1.0, np.nan, 0.0], [np.nan, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "must be finite",
        ),
        (
            np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "not symmetric",
        ),
        (np.diag([1.0, 1.0, -0.1]), "positive semi-definite"),
    ],
)
def test_lna_covariance_trajectory_rejects_invalid_covariance(
    covariance: NDArray[np.float64],
    match: str,
) -> None:
    """Test rejection of non-finite, asymmetric, or indefinite covariance."""
    with pytest.raises(ValueError, match=match):
        LNACovarianceTrajectory(
            times=np.array([0.0]),
            covariance=covariance[np.newaxis, :, :],
        )


def test_lna_covariance_trajectory_allows_roundoff_eigenvalue() -> None:
    """Test tolerance of a negligible negative eigenvalue from round-off."""
    covariance = np.diag([1.0, 1.0, -5e-13])[np.newaxis, :, :]

    trajectory = LNACovarianceTrajectory(
        times=np.array([0.0]),
        covariance=covariance,
    )

    np.testing.assert_array_equal(trajectory.covariance, covariance)


@pytest.mark.parametrize(
    ("initial_covariance", "match"),
    [
        (np.zeros((2, 2)), "must have shape"),
        (
            np.array([[1.0, np.nan, 0.0], [np.nan, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "finite values",
        ),
        (
            np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "must be symmetric",
        ),
        (np.diag([1.0, 1.0, -0.1]), "positive semi-definite"),
    ],
)
def test_solve_lna_covariance_rejects_invalid_initial_covariance(
    initial_covariance: NDArray[np.float64],
    match: str,
) -> None:
    """Test validation of the covariance initial condition."""
    system = _make_system(np.array([0.0], dtype=np.float64))

    with pytest.raises(ValueError, match=match):
        solve_lna_covariance(system, initial_covariance)
