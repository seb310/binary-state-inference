"""Test correctness of AME numerical integration solutions."""

import numpy as np
import pytest
from numpy.typing import NDArray

from bsinference.ame.degree_distributions import (
    DegreeDistribution,
    k_regular_degree_distribution,
)
from bsinference.ame.initial_conditions import independent_bernoulli_initial_conditions
from bsinference.ame.models import SISDynamics
from bsinference.ame.solver import AMETrajectory, solve_ame
from bsinference.ame.state import AMEStateLayout


def test_output_shapes_and_requested_times() -> None:
    """Test that the output shapes and requested times are correct."""
    # Define a simple AME system with a 2-regular degree distribution
    degree_distribution = k_regular_degree_distribution(regular_degree=2)
    layout = AMEStateLayout(degree_distribution)

    # Set initial conditions and dynamics
    s0, i0 = independent_bernoulli_initial_conditions(layout=layout, p0=0.1)
    model = SISDynamics(beta=0.5, gamma=1.0)

    # Define the time grid for integration
    times = np.linspace(0, 1.0, 5)
    n_times = len(times)

    # Solve the AME system
    trajectory = solve_ame(
        layout=layout,
        dynamics=model,
        initial_state_0=s0,
        initial_state_1=i0,
        times=times,
    )

    # Check correct instance type
    assert isinstance(trajectory, AMETrajectory)

    # Check output shapes
    assert trajectory.times.shape == (n_times,)
    assert trajectory.state_0.shape == (n_times, layout.n_states)
    assert trajectory.state_1.shape == (n_times, layout.n_states)

    # Check that the requested times are preserved in the output
    np.testing.assert_array_equal(trajectory.times, times)


def test_initial_condition_reproduction() -> None:
    """Test that the initial conditions are correctly reproduced at t=0."""
    # Define a simple AME system with a 3-regular degree distribution
    distribution = k_regular_degree_distribution(regular_degree=3)
    layout = AMEStateLayout(distribution)

    # Set initial conditions and dynamics
    s0, i0 = independent_bernoulli_initial_conditions(layout=layout, p0=0.2)
    model = SISDynamics(beta=0.3, gamma=0.7)

    # Define the time grid for integration
    times = np.linspace(0, 1.0, 5)

    # Solve the AME system
    trajectory = solve_ame(
        layout=layout,
        dynamics=model,
        initial_state_0=s0,
        initial_state_1=i0,
        times=times,
    )

    # Check that the initial conditions are correctly reproduced at t=0
    np.testing.assert_allclose(trajectory.state_0[0], s0)
    np.testing.assert_allclose(trajectory.state_1[0], i0)


def test_zero_dynamics_produces_constant_trajectory() -> None:
    """Test that a trajectory with beta = gamma = 0 remains constant."""
    # Define a simple AME system with a 3-regular degree distribution
    distribution = k_regular_degree_distribution(regular_degree=3)
    layout = AMEStateLayout(distribution)

    # Set the initial conditions and dynamical model
    s0, i0 = independent_bernoulli_initial_conditions(layout=layout, p0=0.1)
    model = SISDynamics(beta=0.0, gamma=0.0)

    # Define time-grid
    times = np.linspace(0, 1.0, 5)

    # Solve the AME system
    trajectory = solve_ame(
        layout=layout,
        dynamics=model,
        initial_state_0=s0,
        initial_state_1=i0,
        times=times,
    )

    # Define expected outputs
    expected_state_0 = np.broadcast_to(
        s0,
        (len(times), layout.n_states),
    )
    expected_state_1 = np.broadcast_to(
        i0,
        (len(times), layout.n_states),
    )

    # Check that the trajectory remains constant
    np.testing.assert_allclose(
        trajectory.state_0,
        expected_state_0,
    )
    np.testing.assert_allclose(
        trajectory.state_1,
        expected_state_1,
    )


def test_degree_zero_trajectory() -> None:
    """
    Test the degree-zero numerical trajectory against the analytical solution.
    For a degree-zero node under SIS the expected solutions are:
                    i_{0,0}(t) = i_{0,0}(0) * exp(-gamma * t)
                    s_{0,0}(t) = 1 - i_{0,0}(t)
    """
    # Define a simple AME system for degree-zero distribution
    distribution = DegreeDistribution(
        degrees=np.array([0]),
        probabilities=np.array([1.0]),
    )
    layout = AMEStateLayout(distribution)

    # Define initial conditions and dynamical model
    s0, i0 = independent_bernoulli_initial_conditions(layout=layout, p0=0.1)
    beta = 0.5
    gamma = 1.0
    model = SISDynamics(beta=beta, gamma=gamma)

    # Define the time-grid
    times = np.linspace(0, 1, 5)

    # Solve the AME system
    trajectory = solve_ame(
        layout=layout,
        dynamics=model,
        initial_state_0=s0,
        initial_state_1=i0,
        times=times,
    )

    # Define expected outputs
    expected_state_1 = np.exp(-gamma * times)[:, np.newaxis] * i0[np.newaxis, :]
    expected_state_0 = 1.0 - expected_state_1

    # Test equality
    np.testing.assert_allclose(trajectory.state_0, expected_state_0)
    np.testing.assert_allclose(trajectory.state_1, expected_state_1)


def test_per_degree_normalization_across_time() -> None:
    """
    Test that the conditional probabilities for each degree sum to one
    at every requested time.
    """
    # Define a heterogeneous degree distribution
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.25, 0.75]),
    )

    # Construct the AME layout
    layout = AMEStateLayout(distribution)

    # Construct initial conditions
    s0, i0 = independent_bernoulli_initial_conditions(
        layout=layout,
        p0=0.1,
    )

    # Define the dynamical model
    model = SISDynamics(
        beta=0.5,
        gamma=1.0,
    )

    # Define time-grid
    times = np.linspace(0, 1, 5)

    # Solve the AME system
    trajectory = solve_ame(
        layout=layout,
        dynamics=model,
        initial_state_0=s0,
        initial_state_1=i0,
        times=times,
    )

    # Check per-degree normalization across time
    for degree in layout.distribution.degrees:
        degree_mask = layout.degrees == degree
        total = np.sum(
            trajectory.state_0[:, degree_mask] + trajectory.state_1[:, degree_mask],
            axis=1,
        )
        np.testing.assert_allclose(
            total,
            1.0,
            rtol=1e-8,
            atol=1e-10,
            err_msg=f"Conditional probability was not conserved for degree {degree}.",
        )


@pytest.mark.parametrize(
    ("initial_state_0", "initial_state_1", "message"),
    [
        (
            np.array([0.9, 0.1]),
            np.array([0.081, 0.018, 0.001]),
            "initial_state_0 must have shape",
        ),
        (
            np.array([0.729, 0.162, 0.009]),
            np.array([0.9, 0.1]),
            "initial_state_1 must have shape",
        ),
        (
            np.array([0.729, np.nan, 0.009]),
            np.array([0.081, 0.018, 0.001]),
            "initial_state_0 must contain only finite values",
        ),
        (
            np.array([0.729, 0.162, 0.009]),
            np.array([0.081, np.inf, 0.001]),
            "initial_state_1 must contain only finite values",
        ),
        (
            np.array([-0.1, 0.162, 0.009]),
            np.array([0.081, 0.018, 0.001]),
            "initial_state_0 must be non-negative",
        ),
        (
            np.array([0.729, 0.162, 0.009]),
            np.array([-0.1, 0.018, 0.001]),
            "initial_state_1 must be non-negative",
        ),
        (
            np.zeros(3),
            np.zeros(3),
            "Initial probabilities for degree 2 must sum to 1",
        ),
    ],
    ids=[
        "state-0-wrong-shape",
        "state-1-wrong-shape",
        "state-0-non-finite",
        "state-1-non-finite",
        "state-0-negative",
        "state-1-negative",
        "not-normalised",
    ],
)
def test_invalid_initial_states_raise(
    initial_state_0: NDArray[np.float64],
    initial_state_1: NDArray[np.float64],
    message: str,
) -> None:
    """Test that malformed initial AME probability vectors are rejected."""
    layout = AMEStateLayout(k_regular_degree_distribution(regular_degree=2))

    with pytest.raises(ValueError, match=message):
        solve_ame(
            layout=layout,
            dynamics=SISDynamics(beta=0.5, gamma=1.0),
            initial_state_0=initial_state_0,
            initial_state_1=initial_state_1,
            times=np.array([0.0, 1.0]),
        )


@pytest.mark.parametrize(
    ("times", "message"),
    [
        (
            np.array([[0.0, 1.0]]),
            "times must be one-dimensional",
        ),
        (
            np.array([0.0]),
            "times must contain at least two values",
        ),
        (
            np.array([0.0, np.nan]),
            "times must contain only finite values",
        ),
        (
            np.array([0.0, 0.5, 0.5]),
            "times must be strictly increasing",
        ),
        (
            np.array([0.0, 1.0, 0.5]),
            "times must be strictly increasing",
        ),
    ],
    ids=[
        "two-dimensional",
        "too-short",
        "non-finite",
        "repeated",
        "decreasing",
    ],
)
def test_invalid_time_grids_raise(
    times: NDArray[np.float64],
    message: str,
) -> None:
    """Test that invalid evaluation-time grids are rejected."""
    layout = AMEStateLayout(k_regular_degree_distribution(regular_degree=2))
    state_0, state_1 = independent_bernoulli_initial_conditions(
        layout=layout,
        p0=0.1,
    )

    with pytest.raises(ValueError, match=message):
        solve_ame(
            layout=layout,
            dynamics=SISDynamics(beta=0.5, gamma=1.0),
            initial_state_0=state_0,
            initial_state_1=state_1,
            times=times,
        )


@pytest.mark.parametrize(
    ("rtol", "atol", "message"),
    [
        (0.0, 1e-10, "rtol must be positive and finite"),
        (-1e-8, 1e-10, "rtol must be positive and finite"),
        (np.nan, 1e-10, "rtol must be positive and finite"),
        (np.inf, 1e-10, "rtol must be positive and finite"),
        (1e-8, 0.0, "atol must be positive and finite"),
        (1e-8, -1e-10, "atol must be positive and finite"),
        (1e-8, np.nan, "atol must be positive and finite"),
        (1e-8, np.inf, "atol must be positive and finite"),
    ],
    ids=[
        "zero-rtol",
        "negative-rtol",
        "nan-rtol",
        "infinite-rtol",
        "zero-atol",
        "negative-atol",
        "nan-atol",
        "infinite-atol",
    ],
)
def test_invalid_solver_tolerances_raise(
    rtol: float,
    atol: float,
    message: str,
) -> None:
    """Test that non-positive or non-finite solver tolerances are rejected."""
    layout = AMEStateLayout(k_regular_degree_distribution(regular_degree=2))
    state_0, state_1 = independent_bernoulli_initial_conditions(
        layout=layout,
        p0=0.1,
    )

    with pytest.raises(ValueError, match=message):
        solve_ame(
            layout=layout,
            dynamics=SISDynamics(beta=0.5, gamma=1.0),
            initial_state_0=state_0,
            initial_state_1=state_1,
            times=np.array([0.0, 1.0]),
            rtol=rtol,
            atol=atol,
        )


def test_ame_trajectory_accepts_valid_single_time() -> None:
    """Test that a valid trajectory may contain a single evaluation time."""
    trajectory = AMETrajectory(
        times=np.array([0.0]),
        state_0=np.array([[0.7, 0.2]], dtype=np.float64),
        state_1=np.array([[0.1, 0.0]], dtype=np.float64),
    )

    np.testing.assert_array_equal(trajectory.times, np.array([0.0]))
    assert trajectory.state_0.shape == (1, 2)
    assert trajectory.state_1.shape == (1, 2)


@pytest.mark.parametrize(
    ("times", "state_0", "state_1", "message"),
    [
        (
            np.array([[0.0, 1.0]]),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            "times must be one-dimensional",
        ),
        (
            np.array([]),
            np.zeros((0, 2)),
            np.zeros((0, 2)),
            "times cannot be empty",
        ),
        (
            np.array([0.0, 1.0]),
            np.zeros(2),
            np.zeros((2, 2)),
            "state_0 must be two-dimensional",
        ),
        (
            np.array([0.0, 1.0]),
            np.zeros((2, 2)),
            np.zeros(2),
            "state_1 must be two-dimensional",
        ),
        (
            np.array([0.0, 1.0]),
            np.zeros((2, 2)),
            np.zeros((2, 3)),
            "state_0 and state_1 must have equal shapes",
        ),
        (
            np.array([0.0, 0.5, 1.0]),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            "The first state-array dimension must equal the number of times",
        ),
        (
            np.array([0.0, 1.0]),
            np.zeros((2, 0)),
            np.zeros((2, 0)),
            "state arrays must contain at least one AME state",
        ),
        (
            np.array([0.0, np.nan]),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            "times must contain only finite values",
        ),
        (
            np.array([0.0, 1.0]),
            np.array([[0.7, np.nan], [0.6, 0.2]]),
            np.zeros((2, 2)),
            "state_0 must contain only finite values",
        ),
        (
            np.array([0.0, 1.0]),
            np.zeros((2, 2)),
            np.array([[0.1, 0.2], [np.inf, 0.1]]),
            "state_1 must contain only finite values",
        ),
        (
            np.array([0.0, 0.5, 0.5]),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            "times must be strictly increasing",
        ),
        (
            np.array([0.0, 1.0, 0.5]),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            "times must be strictly increasing",
        ),
    ],
    ids=[
        "two-dimensional-times",
        "empty-times",
        "one-dimensional-state-0",
        "one-dimensional-state-1",
        "unequal-state-shapes",
        "time-state-row-mismatch",
        "empty-state-axis",
        "non-finite-times",
        "non-finite-state-0",
        "non-finite-state-1",
        "repeated-times",
        "decreasing-times",
    ],
)
def test_invalid_ame_trajectory_arrays_raise(
    times: NDArray[np.float64],
    state_0: NDArray[np.float64],
    state_1: NDArray[np.float64],
    message: str,
) -> None:
    """Test that directly constructed malformed trajectories are rejected."""
    with pytest.raises(ValueError, match=message):
        AMETrajectory(
            times=times,
            state_0=state_0,
            state_1=state_1,
        )
