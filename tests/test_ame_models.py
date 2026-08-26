"""Tests for the neighbourhood-resolved AME models."""

import numpy as np
import pytest

from bsinference.ame.degree_distributions import (
    k_regular_degree_distribution,
)
from bsinference.ame.models import NodeTransitionRates, SISDynamics
from bsinference.ame.state import AMEStateLayout


def test_sis_rates_for_known_layout() -> None:
    """
    Test the SIS transition rates for a known layout. Expected rates
    should be: F_{k, m} = beta * m and R_{k, m} = gamma.

    For the chosen 3-regular graph, the layout has 4 states:
                (3, 0), (3, 1), (3, 2), (3, 3).
    With beta = 0.5 and gamma = 0.2, the expected rates are:
                forward: [0.0, 0.5, 1.0, 1.5]
                reverse: [0.2, 0.2, 0.2, 0.2]
    """
    # Create a degree distribution and layout for a 3-regular graph
    distribution = k_regular_degree_distribution(
        regular_degree=3,
    )

    # Create the AME state layout
    layout = AMEStateLayout(distribution)

    # Define the SIS parameters
    beta = 0.5
    gamma = 0.2

    # Instantiate the SIS dynamics model
    sis_dynamics = SISDynamics(beta=beta, gamma=gamma)

    # Compute the transition rates at time t=0
    t = 0.0
    transition_rates = sis_dynamics.transition_rates(
        t=t,
        layout=layout,
        state_0=np.zeros(layout.n_states, dtype=np.float64),
        state_1=np.zeros(layout.n_states, dtype=np.float64),
    )

    # Expected forward and reverse rates
    expected_forward_rates = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    expected_reverse_rates = np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float64)

    # Assert that the computed transition rates match the expected rates
    np.testing.assert_allclose(transition_rates.forward, expected_forward_rates)
    np.testing.assert_allclose(transition_rates.reverse, expected_reverse_rates)


def test_sis_transition_rates_shape() -> None:
    """
    Test that the transition rates returned by the SIS model have the
    correct shape, which should match the number of states in the layout.
    """
    # Create a degree distribution and layout for a 4-regular graph
    distribution = k_regular_degree_distribution(
        regular_degree=4,
    )

    # Create the AME state layout
    layout = AMEStateLayout(distribution)

    # Define the SIS parameters
    beta = 0.3
    gamma = 0.1

    # Instantiate the SIS dynamics model
    sis_dynamics = SISDynamics(beta=beta, gamma=gamma)

    # Compute the transition rates at time t=0
    t = 0.0
    transition_rates = sis_dynamics.transition_rates(
        t=t,
        layout=layout,
        state_0=np.zeros(layout.n_states, dtype=np.float64),
        state_1=np.zeros(layout.n_states, dtype=np.float64),
    )

    # Assert that the shapes of forward and reverse rates match the number of states
    assert transition_rates.forward.shape == (layout.n_states,)
    assert transition_rates.reverse.shape == (layout.n_states,)


def test_sis_transition_rates_dtypes() -> None:
    """
    Test that the transition rates returned by the SIS model have the
    correct data type, which should be np.float64.
    """
    # Create a degree distribution and layout for a 5-regular graph
    distribution = k_regular_degree_distribution(
        regular_degree=5,
    )

    # Create the AME state layout
    layout = AMEStateLayout(distribution)

    # Use integer values for beta and gamma to test dtype conversion.
    beta = 1
    gamma = 4

    # Instantiate the SIS dynamics model
    sis_dynamics = SISDynamics(beta=beta, gamma=gamma)

    # Compute the transition rates at time t=0
    t = 0.0
    transition_rates = sis_dynamics.transition_rates(
        t=t,
        layout=layout,
        state_0=np.zeros(layout.n_states, dtype=np.float64),
        state_1=np.zeros(layout.n_states, dtype=np.float64),
    )

    # Assert that the data types of forward and reverse rates are np.float64
    assert transition_rates.forward.dtype == np.float64
    assert transition_rates.reverse.dtype == np.float64


def test_sis_rates_are_independent_of_t_and_states() -> None:
    """
    Test that the transition rates returned by the SIS model are independent
    of time t and the current state vectors.
    """
    # Create a degree distribution and layout for a 3-regular graph
    distribution = k_regular_degree_distribution(
        regular_degree=3,
    )

    # Create the AME state layout
    layout = AMEStateLayout(distribution)

    # Define the SIS parameters
    beta = 0.5
    gamma = 0.2

    # Instantiate the SIS dynamics model
    sis_dynamics = SISDynamics(beta=beta, gamma=gamma)

    # Compute the transition rates at different times and states
    t1 = 0.0
    t2 = 10.0
    fully_susceptible_state_0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    fully_susceptible_state_1 = np.zeros(4, dtype=np.float64)
    fully_infected_state_0 = np.zeros(4, dtype=np.float64)
    fully_infected_state_1 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    # Define baseline rates
    baseline_rates = sis_dynamics.transition_rates(
        t=t1,
        layout=layout,
        state_0=fully_susceptible_state_0,
        state_1=fully_susceptible_state_1,
    )

    # Compute rates at a different time
    different_time_rates = sis_dynamics.transition_rates(
        t=t2,
        layout=layout,
        state_0=fully_susceptible_state_0,
        state_1=fully_susceptible_state_1,
    )

    # Compute rates with different state vectors
    different_state_rates = sis_dynamics.transition_rates(
        t=t1,
        layout=layout,
        state_0=fully_infected_state_0,
        state_1=fully_infected_state_1,
    )

    # Assert that the rates are independent of time and state vectors
    np.testing.assert_allclose(baseline_rates.forward, different_time_rates.forward)
    np.testing.assert_allclose(baseline_rates.reverse, different_time_rates.reverse)
    np.testing.assert_allclose(baseline_rates.forward, different_state_rates.forward)
    np.testing.assert_allclose(baseline_rates.reverse, different_state_rates.reverse)


def test_sis_zero_rate_boundaries() -> None:
    """
    Test beta = 0 and gamma = 0 independently to ensure forward and reverse
    rates are controlled independently.
    """
    # Create degree distribution and layout for a 3-regular graph
    distribution = k_regular_degree_distribution(
        regular_degree=3,
    )
    layout = AMEStateLayout(distribution)

    # Define susceptible and infected states
    susceptible_state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    infected_state = np.zeros(layout.n_states, dtype=np.float64)

    # Test beta = 0 (no infection)
    sis_dynamics_no_infection = SISDynamics(beta=0.0, gamma=0.2)
    rates_no_infection = sis_dynamics_no_infection.transition_rates(
        t=0.0,
        layout=layout,
        state_0=susceptible_state,
        state_1=infected_state,
    )
    np.testing.assert_allclose(
        rates_no_infection.forward,
        0.0,
    )
    np.testing.assert_allclose(
        rates_no_infection.reverse,
        0.2,
    )

    # Test gamma = 0 (no recovery)
    sis_dynamics_no_recovery = SISDynamics(beta=0.5, gamma=0.0)
    rates_no_recovery = sis_dynamics_no_recovery.transition_rates(
        t=0.0,
        layout=layout,
        state_0=susceptible_state,
        state_1=infected_state,
    )
    expected_forward = np.array([0.0, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(rates_no_recovery.forward, expected_forward)
    np.testing.assert_allclose(
        rates_no_recovery.reverse,
        0.0,
    )


@pytest.mark.parametrize(
    ("beta", "gamma", "message"),
    [
        (-0.1, 0.2, "beta"),
        (np.nan, 0.2, "beta"),
        (np.inf, 0.2, "beta"),
        (-np.inf, 0.2, "beta"),
        (0.5, -0.2, "gamma"),
        (0.5, np.nan, "gamma"),
        (0.5, np.inf, "gamma"),
        (0.5, -np.inf, "gamma"),
    ],
)
def test_invalid_sis_parameters_raise(
    beta: float,
    gamma: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        SISDynamics(
            beta=beta,
            gamma=gamma,
        )


@pytest.mark.parametrize(
    ("forward", "reverse", "message"),
    [
        (
            np.array([[0.0, 1.0]]),
            np.array([0.0, 1.0]),
            "forward rates must be one-dimensional",
        ),
        (
            np.array([0.0, 1.0]),
            np.array([[0.0, 1.0]]),
            "reverse rates must be one-dimensional",
        ),
        (
            np.array([0.0]),
            np.array([0.0, 1.0]),
            "forward and reverse rates must have equal lengths",
        ),
        (
            np.array([0.0, np.nan]),
            np.array([0.0, 1.0]),
            "forward rates must be finite",
        ),
        (
            np.array([0.0, 1.0]),
            np.array([0.0, np.inf]),
            "reverse rates must be finite",
        ),
        (
            np.array([0.0, -1.0]),
            np.array([0.0, 1.0]),
            "forward rates must be non-negative",
        ),
        (
            np.array([0.0, 1.0]),
            np.array([0.0, -1.0]),
            "reverse rates must be non-negative",
        ),
    ],
)
def test_invalid_node_transition_rates_raise(
    forward: np.ndarray,
    reverse: np.ndarray,
    message: str,
) -> None:
    """Test that malformed node-transition rate arrays are rejected."""
    with pytest.raises(ValueError, match=message):
        NodeTransitionRates(
            forward=forward,
            reverse=reverse,
        )
