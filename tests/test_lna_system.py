"""Tests for LNA system trajectories and their generic builder."""

import numpy as np
import pytest
from numpy.typing import NDArray

from bsinference.ame.degree_distributions import DegreeDistribution
from bsinference.ame.observables import ReducedAMETrajectory
from bsinference.ame.solver import AMETrajectory
from bsinference.ame.state import AMEStateLayout
from bsinference.lna.system import LNASystemTrajectory, build_lna_system


def _coefficient_arrays(
    n_times: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Construct valid reduced mean, Jacobian, and diffusion arrays."""
    mean = np.zeros((n_times, 3), dtype=np.float64)
    jacobian = np.zeros((n_times, 3, 3), dtype=np.float64)
    diffusion = np.repeat(
        np.eye(3, dtype=np.float64)[np.newaxis, :, :], n_times, axis=0
    )
    return mean, jacobian, diffusion


def test_lna_system_trajectory_accepts_valid_arrays() -> None:
    """Test a valid system trajectory with an arbitrary time origin."""
    times = np.array([-1.0, 0.5], dtype=np.float64)
    mean, jacobian, diffusion = _coefficient_arrays(len(times))

    system = LNASystemTrajectory(
        times=times,
        mean=mean,
        jacobian=jacobian,
        diffusion=diffusion,
    )

    np.testing.assert_array_equal(system.times, times)
    np.testing.assert_array_equal(system.mean, mean)
    np.testing.assert_array_equal(system.jacobian, jacobian)
    np.testing.assert_array_equal(system.diffusion, diffusion)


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
def test_lna_system_trajectory_rejects_invalid_times(
    times: NDArray[np.float64],
    match: str,
) -> None:
    """Test rejection of malformed, empty, or invalid time arrays."""
    n_times = times.shape[0] if times.ndim > 0 else 1
    mean, jacobian, diffusion = _coefficient_arrays(n_times)

    with pytest.raises(ValueError, match=match):
        LNASystemTrajectory(
            times=times,
            mean=mean,
            jacobian=jacobian,
            diffusion=diffusion,
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("mean", np.zeros((2, 2)), "mean must have shape"),
        ("jacobian", np.zeros((2, 2, 2)), "jacobian must have shape"),
        ("diffusion", np.zeros((2, 2, 2)), "diffusion must have shape"),
    ],
)
def test_lna_system_trajectory_rejects_incorrect_shapes(
    field: str,
    value: NDArray[np.float64],
    match: str,
) -> None:
    """Test that every data array has the required reduced-system shape."""
    times = np.array([0.0, 1.0])
    mean, jacobian, diffusion = _coefficient_arrays(len(times))
    arrays = {
        "mean": mean,
        "jacobian": jacobian,
        "diffusion": diffusion,
    }
    arrays[field] = value

    with pytest.raises(ValueError, match=match):
        LNASystemTrajectory(times=times, **arrays)


@pytest.mark.parametrize("field", ["mean", "jacobian", "diffusion"])
def test_lna_system_trajectory_rejects_non_finite_coefficients(field: str) -> None:
    """Test that mean and coefficient arrays must contain finite values."""
    times = np.array([0.0, 1.0])
    mean, jacobian, diffusion = _coefficient_arrays(len(times))
    arrays = {
        "mean": mean,
        "jacobian": jacobian,
        "diffusion": diffusion,
    }
    arrays[field].flat[0] = np.nan

    with pytest.raises(ValueError, match=rf"{field} must be finite"):
        LNASystemTrajectory(times=times, **arrays)


def test_lna_system_trajectory_rejects_asymmetric_diffusion() -> None:
    """Test that every diffusion matrix must be symmetric."""
    times = np.array([0.0, 1.0])
    mean, jacobian, diffusion = _coefficient_arrays(len(times))
    diffusion[1, 0, 1] = 0.1

    with pytest.raises(ValueError, match="time index 1 is not symmetric"):
        LNASystemTrajectory(times, mean, jacobian, diffusion)


def test_lna_system_trajectory_rejects_indefinite_diffusion() -> None:
    """Test rejection of a materially negative diffusion eigenvalue."""
    times = np.array([0.0, 1.0])
    mean, jacobian, diffusion = _coefficient_arrays(len(times))
    diffusion[1, 0, 0] = -0.1

    with pytest.raises(ValueError, match="time index 1 is not positive semi-definite"):
        LNASystemTrajectory(times, mean, jacobian, diffusion)


def test_lna_system_trajectory_allows_roundoff_eigenvalue() -> None:
    """Test tolerance of a negligible negative eigenvalue from round-off."""
    times = np.array([0.0, 1.0])
    mean, jacobian, diffusion = _coefficient_arrays(len(times))
    diffusion[1, 0, 0] = -5e-13

    system = LNASystemTrajectory(times, mean, jacobian, diffusion)

    np.testing.assert_array_equal(system.diffusion, diffusion)


class _RecordingLNAModel:
    """Minimal structural LNA model used to test the generic builder."""

    def __init__(self) -> None:
        self.trajectory: AMETrajectory | None = None
        self.layout: AMEStateLayout | None = None
        self.reduced_trajectory: ReducedAMETrajectory | None = None

    def compute_coefficients(
        self,
        trajectory: AMETrajectory,
        layout: AMEStateLayout,
        reduced_trajectory: ReducedAMETrajectory,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Record inputs and return valid deterministic coefficients."""
        self.trajectory = trajectory
        self.layout = layout
        self.reduced_trajectory = reduced_trajectory
        n_times = len(trajectory.times)
        jacobian = np.repeat(
            np.eye(3, dtype=np.float64)[np.newaxis, :, :],
            n_times,
            axis=0,
        )
        diffusion = 2.0 * jacobian
        return jacobian, diffusion


def test_build_lna_system_reduces_mean_and_calls_model() -> None:
    """Test generic reduction, model dispatch, and system assembly."""
    layout = AMEStateLayout(
        DegreeDistribution(
            degrees=np.array([1]),
            probabilities=np.array([1.0]),
        )
    )
    trajectory = AMETrajectory(
        times=np.array([-1.0, 1.0]),
        state_0=np.array([[0.75, 0.0], [0.2, 0.3]]),
        state_1=np.array([[0.0, 0.25], [0.1, 0.4]]),
    )
    model = _RecordingLNAModel()

    system = build_lna_system(trajectory, layout, model)

    expected_mean = np.array([[0.75, 0.0, 0.75], [0.5, 0.3, 0.2]])
    expected_jacobian = np.repeat(np.eye(3)[np.newaxis, :, :], 2, axis=0)
    np.testing.assert_array_equal(system.times, trajectory.times)
    np.testing.assert_allclose(system.mean, expected_mean)
    np.testing.assert_array_equal(system.jacobian, expected_jacobian)
    np.testing.assert_array_equal(system.diffusion, 2.0 * expected_jacobian)
    assert model.trajectory is trajectory
    assert model.layout is layout
    assert model.reduced_trajectory is not None
    np.testing.assert_allclose(model.reduced_trajectory.state, expected_mean)
