"""Tests for the closure functions in the AME framework."""

import numpy as np

from bsinference.ame.closures import (
    EffectiveNeighbourRates,
    effective_neighbour_rates,
)
from bsinference.ame.degree_distributions import (
    DegreeDistribution,
    k_regular_degree_distribution,
)
from bsinference.ame.models import NodeTransitionRates, SISDynamics
from bsinference.ame.state import AMEStateLayout


def test_effective_neighbourhood_rates_on_known_layout() -> None:
    """
    Test that the closure functions return correct values on a known layout and state.

    We consider a 2-regular degree distribution with arbitrarily defined (k, m) fractions
    and transition rates. The forward and reverse rates are explicitly chosen to be
    non-constant across (k, m) classes and the expected effective rates are computed manually.
    """
    distribution = k_regular_degree_distribution(regular_degree=2)
    layout = AMEStateLayout(distribution)

    state_0 = np.array([0.2, 0.3, 0.1])
    state_1 = np.array([0.1, 0.2, 0.1])

    transition_rates = NodeTransitionRates(
        forward=np.array([1.0, 2.0, 4.0]), reverse=np.array([5.0, 3.0, 1.0])
    )

    expected_forward_around_state_0 = 10.0 / 7.0
    expected_forward_around_state_1 = 2.8
    expected_reverse_around_state_0 = 4.0
    expected_reverse_around_state_1 = 2.0

    effective_rates = effective_neighbour_rates(
        layout=layout,
        state_0=state_0,
        state_1=state_1,
        transition_rates=transition_rates,
    )

    np.testing.assert_allclose(
        effective_rates.forward_around_state_0, expected_forward_around_state_0
    )
    np.testing.assert_allclose(
        effective_rates.forward_around_state_1, expected_forward_around_state_1
    )
    np.testing.assert_allclose(
        effective_rates.reverse_around_state_0, expected_reverse_around_state_0
    )
    np.testing.assert_allclose(
        effective_rates.reverse_around_state_1, expected_reverse_around_state_1
    )


def test_sis_recovery_rate_identity() -> None:
    """
    Test that, for an SIS model, the effective recovery rate around a node in
    state 0 = the effective recovery rate around a node in state 1 = the recovery rate gamma.
    """
    distribution = k_regular_degree_distribution(regular_degree=3)
    layout = AMEStateLayout(distribution)

    beta = 0.5
    gamma = 0.2

    state_0 = np.array([0.1, 0.1, 0.2, 0.1], dtype=np.float64)
    state_1 = np.array([0.1, 0.2, 0.1, 0.1], dtype=np.float64)

    sis_dynamics = SISDynamics(beta=beta, gamma=gamma)
    transition_rates = sis_dynamics.transition_rates(
        t=0.0,
        layout=layout,
        state_0=state_0,
        state_1=state_1,
    )

    effective_rates = effective_neighbour_rates(
        layout=layout,
        state_0=state_0,
        state_1=state_1,
        transition_rates=transition_rates,
    )

    np.testing.assert_allclose(
        effective_rates.reverse_around_state_0,
        gamma,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        effective_rates.reverse_around_state_1,
        gamma,
        rtol=1e-12,
    )


def test_zero_denominators_return_zero_rates() -> None:
    """
    Test that if the denominator in the effective rate calculation is zero,
    the effective rate is returned as zero.
    """
    distribution = k_regular_degree_distribution(regular_degree=3)
    layout = AMEStateLayout(distribution)

    state_0 = np.zeros(layout.n_states, dtype=np.float64)
    state_1 = np.zeros(layout.n_states, dtype=np.float64)

    transition_rates = NodeTransitionRates(
        forward=np.array([1.0, 2.0, 3.0, 4.0]), reverse=np.array([5.0, 6.0, 7.0, 8.0])
    )

    effective_rates = effective_neighbour_rates(
        layout=layout,
        state_0=state_0,
        state_1=state_1,
        transition_rates=transition_rates,
    )

    np.testing.assert_allclose(effective_rates.forward_around_state_0, 0.0)
    np.testing.assert_allclose(effective_rates.forward_around_state_1, 0.0)
    np.testing.assert_allclose(effective_rates.reverse_around_state_0, 0.0)
    np.testing.assert_allclose(effective_rates.reverse_around_state_1, 0.0)


def test_effective_neighbour_rates_use_degree_distribution_weights() -> None:
    """Test that closure averages include the degree probabilities P(k)."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 2]),
        probabilities=np.array([0.25, 0.75]),
    )
    layout = AMEStateLayout(distribution)

    # The layout is (1, 0), (1, 1), (2, 0), (2, 1), (2, 2).
    state_0 = np.array([0.4, 0.1, 0.2, 0.2, 0.1], dtype=np.float64)
    state_1 = np.array([0.2, 0.3, 0.1, 0.2, 0.2], dtype=np.float64)
    transition_rates = NodeTransitionRates(
        forward=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        reverse=np.array([6.0, 7.0, 8.0, 9.0, 10.0]),
    )

    effective_rates = effective_neighbour_rates(
        layout=layout,
        state_0=state_0,
        state_1=state_1,
        transition_rates=transition_rates,
    )

    np.testing.assert_allclose(
        effective_rates.forward_around_state_0,
        32.0 / 11.0,
    )
    np.testing.assert_allclose(
        effective_rates.forward_around_state_1,
        56.0 / 13.0,
    )
    np.testing.assert_allclose(
        effective_rates.reverse_around_state_0,
        57.0 / 7.0,
    )
    np.testing.assert_allclose(
        effective_rates.reverse_around_state_1,
        65.0 / 7.0,
    )


def test_effective_neighbour_rates_returns_finite_scalars() -> None:
    """Test the result type and fields for valid, non-degenerate inputs."""
    distribution = k_regular_degree_distribution(regular_degree=2)
    layout = AMEStateLayout(distribution)
    state_0 = np.array([0.2, 0.3, 0.1], dtype=np.float64)
    state_1 = np.array([0.1, 0.2, 0.1], dtype=np.float64)
    transition_rates = NodeTransitionRates(
        forward=np.array([1.0, 2.0, 4.0]),
        reverse=np.array([5.0, 3.0, 1.0]),
    )

    effective_rates = effective_neighbour_rates(
        layout=layout,
        state_0=state_0,
        state_1=state_1,
        transition_rates=transition_rates,
    )

    assert isinstance(effective_rates, EffectiveNeighbourRates)

    rate_values = (
        effective_rates.forward_around_state_0,
        effective_rates.forward_around_state_1,
        effective_rates.reverse_around_state_0,
        effective_rates.reverse_around_state_1,
    )
    assert all(np.isscalar(rate) for rate in rate_values)
    assert all(np.isfinite(rate) for rate in rate_values)
