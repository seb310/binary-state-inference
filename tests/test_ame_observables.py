"""Tests for the reduced AME trajectory observables."""

import numpy as np
import pytest

from bsinference.ame.degree_distributions import DegreeDistribution
from bsinference.ame.initial_conditions import independent_bernoulli_initial_conditions
from bsinference.ame.models import SISDynamics
from bsinference.ame.observables import ReducedAMETrajectory, reduce_ame_trajectory
from bsinference.ame.solver import AMETrajectory, solve_ame
from bsinference.ame.state import AMEStateLayout


def test_reduced_observables_at_t0() -> None:
    """Test reduced observables for independent Bernoulli initial conditions."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.25, 0.75]),
    )
    layout = AMEStateLayout(distribution)

    p0 = 0.1
    state_0, state_1 = independent_bernoulli_initial_conditions(
        layout=layout,
        p0=p0,
    )

    trajectory = AMETrajectory(
        times=np.array([0.0]),
        state_0=state_0[np.newaxis, :],
        state_1=state_1[np.newaxis, :],
    )

    reduced = reduce_ame_trajectory(
        trajectory=trajectory,
        layout=layout,
    )

    expected_s = 1.0 - p0
    expected_si = distribution.mean_degree * p0 * (1.0 - p0)
    expected_ss = distribution.mean_degree * (1.0 - p0) ** 2

    np.testing.assert_allclose(reduced.susceptible, [expected_s])
    np.testing.assert_allclose(
        reduced.susceptible_infected,
        [expected_si],
    )
    np.testing.assert_allclose(
        reduced.susceptible_susceptible,
        [expected_ss],
    )


def test_reduced_trajectory_shapes_and_times() -> None:
    """Test that the reduced trajectory has correct shapes and preserves times."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.25, 0.75]),
    )
    layout = AMEStateLayout(distribution)

    p0 = 0.1
    s0, i0 = independent_bernoulli_initial_conditions(
        layout=layout,
        p0=p0,
    )

    model = SISDynamics(beta=0.5, gamma=1.0)

    times = np.linspace(0, 1, 5)

    trajectory = solve_ame(
        layout=layout,
        dynamics=model,
        initial_state_0=s0,
        initial_state_1=i0,
        times=times,
    )

    reduced_trajectory = reduce_ame_trajectory(
        trajectory=trajectory,
        layout=layout,
    )

    # Check correct return type
    assert isinstance(reduced_trajectory, ReducedAMETrajectory)

    # Check shape of time array
    assert reduced_trajectory.times.shape == (len(times),)

    # Check observables shapes
    assert reduced_trajectory.susceptible.shape == (len(times),)
    assert reduced_trajectory.susceptible_infected.shape == (len(times),)
    assert reduced_trajectory.susceptible_susceptible.shape == (len(times),)

    # Check state shape
    assert reduced_trajectory.state.shape == (len(times), 3)

    # Check original times are preserved
    np.testing.assert_array_equal(reduced_trajectory.times, times)

    # Check state columns have documented order
    np.testing.assert_array_equal(
        reduced_trajectory.state[:, 0],
        reduced_trajectory.susceptible,
    )
    np.testing.assert_array_equal(
        reduced_trajectory.state[:, 1],
        reduced_trajectory.susceptible_infected,
    )
    np.testing.assert_array_equal(
        reduced_trajectory.state[:, 2],
        reduced_trajectory.susceptible_susceptible,
    )


def test_degree_zero_reduced_observables() -> None:
    """Test reduced observables for a degree-zero network."""
    distribution = DegreeDistribution(
        degrees=np.array([0]),
        probabilities=np.array([1.0]),
    )

    layout = AMEStateLayout(distribution)

    s0, i0 = independent_bernoulli_initial_conditions(layout=layout, p0=0.3)

    model = SISDynamics(beta=0.5, gamma=1.0)

    times = np.linspace(0, 1, 5)

    trajectory = solve_ame(
        layout=layout,
        dynamics=model,
        initial_state_0=s0,
        initial_state_1=i0,
        times=times,
    )

    reduced_trajectory = reduce_ame_trajectory(trajectory=trajectory, layout=layout)

    # Check layout contains only one AME class
    np.testing.assert_array_equal(layout.states, np.array([[0, 0]]))

    # Check that \phi_s(t) = P(0) * s_{0,0}(t) = 1 * s_{0,0}(t) = s_{0,0}(t)
    np.testing.assert_array_equal(
        reduced_trajectory.susceptible,
        trajectory.state_0[:, 0],
    )

    # Check that the fraction of susceptible nodes increases over time
    assert np.all(np.diff(reduced_trajectory.susceptible) >= 0.0)

    # Check SI fraction is equal to zero
    np.testing.assert_array_equal(
        reduced_trajectory.susceptible_infected,
        np.zeros_like(reduced_trajectory.susceptible_infected),
    )

    # Check SS fraction is equal to zero
    np.testing.assert_array_equal(
        reduced_trajectory.susceptible_susceptible,
        np.zeros_like(reduced_trajectory.susceptible_susceptible),
    )


def test_manual_reduced_observable_sums() -> None:
    """Test reduced observables for manually constructed AME states."""
    # Construct deliberately chosen state arrays internally.
    distribution = DegreeDistribution(
        degrees=np.array([1, 2]),
        probabilities=np.array([0.25, 0.75]),
    )
    layout = AMEStateLayout(distribution)

    # Define two different s_{k,m}(t) states to test
    state_0_a = np.array([0.2, 0.3, 0.1, 0.2, 0.1])
    state_1_a = np.zeros_like(state_0_a)  # State 1 not used by reduce_ame_trajectory
    state_0_b = np.array([0.1, 0.2, 0.2, 0.4, 0.1])
    state_1_b = np.zeros_like(state_0_b)

    # Define times
    times = np.array([0.0, 1.0])

    # Define the AME trajectory
    trajectory = AMETrajectory(
        times=times,
        state_0=np.stack((state_0_a, state_0_b)),
        state_1=np.stack((state_1_a, state_1_b)),
    )

    # Construct the reduced trajectory
    reduced_trajectory = reduce_ame_trajectory(
        trajectory=trajectory,
        layout=layout,
    )

    # Define expected state arrays
    expected_susceptible = np.array([0.425, 0.6])
    expected_susceptible_infected = np.array([0.375, 0.5])
    expected_susceptible_susceptible = np.array([0.35, 0.625])

    # Check observables match expected values
    np.testing.assert_allclose(
        reduced_trajectory.susceptible,
        expected_susceptible,
    )
    np.testing.assert_allclose(
        reduced_trajectory.susceptible_infected,
        expected_susceptible_infected,
    )
    np.testing.assert_allclose(
        reduced_trajectory.susceptible_susceptible,
        expected_susceptible_susceptible,
    )


def test_incompatible_layout_raises() -> None:
    """Test that reduction rejects a layout with the wrong number of states."""
    trajectory = AMETrajectory(
        times=np.array([0.0, 1.0]),
        state_0=np.array(
            [
                [0.6, 0.1],
                [0.7, 0.1],
            ]
        ),
        state_1=np.array(
            [
                [0.2, 0.1],
                [0.1, 0.1],
            ]
        ),
    )

    incompatible_distribution = DegreeDistribution(
        degrees=np.array([2]),
        probabilities=np.array([1.0]),
    )
    incompatible_layout = AMEStateLayout(incompatible_distribution)

    with pytest.raises(
        ValueError,
        match="trajectory state arrays must have 3 columns",
    ):
        reduce_ame_trajectory(
            trajectory=trajectory,
            layout=incompatible_layout,
        )
