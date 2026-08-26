"""Tests for the AME initial conditions."""

import numpy as np
import pytest

from bsinference.ame.degree_distributions import (
    k_regular_degree_distribution,
    power_law_degree_distribution,
)
from bsinference.ame.initial_conditions import independent_bernoulli_initial_conditions
from bsinference.ame.state import AMEStateLayout


def test_degree_two_initial_conditions() -> None:
    """Test the initial conditions for a 2-regular graph."""
    distribution = k_regular_degree_distribution(
        regular_degree=2,
    )
    layout = AMEStateLayout(distribution)

    p0 = 0.25
    s0, i0 = independent_bernoulli_initial_conditions(layout, p0)

    expected_s0 = np.array(
        [
            0.421875,
            0.28125,
            0.046875,
        ]
    )
    expected_i0 = np.array(
        [
            0.140625,
            0.09375,
            0.015625,
        ]
    )

    np.testing.assert_allclose(s0, expected_s0)
    np.testing.assert_allclose(i0, expected_i0)

    assert s0.shape == (layout.n_states,)
    assert i0.shape == (layout.n_states,)


def test_initial_conditions_are_normalised_per_degree() -> None:
    """
    Test that the initial conditions are normalised per degree. i.e. that for
    every k, sum_m s_{k,m}(0) + i_{k,m}(0) = 1.
    """
    distribution = power_law_degree_distribution(
        exponent=2.5,
        k_min=1,
        k_max=10,
    )
    layout = AMEStateLayout(distribution)

    s0, i0 = independent_bernoulli_initial_conditions(layout, p0=0.3)

    for k in distribution.degrees:
        degree_mask = layout.degrees == k
        total_probability = np.sum(s0[degree_mask] + i0[degree_mask])
        np.testing.assert_allclose(total_probability, 1.0)


def test_initial_susceptible_and_infected_fractions() -> None:
    """Test that the initial susceptible and infected fractions are correct."""
    distribution = power_law_degree_distribution(
        exponent=2.5,
        k_min=1,
        k_max=10,
    )
    layout = AMEStateLayout(distribution)

    p0 = 0.2
    s0, i0 = independent_bernoulli_initial_conditions(layout, p0=p0)

    phi_s0 = np.sum(layout.degree_weights * s0)
    phi_i0 = np.sum(layout.degree_weights * i0)

    np.testing.assert_allclose(phi_s0, 1.0 - p0)
    np.testing.assert_allclose(phi_i0, p0)
    np.testing.assert_allclose(phi_s0 + phi_i0, 1.0)


def test_initial_si_and_ss_densities() -> None:
    """
    Test that the initial SI and SS densities are correct. For independent
    infection, the initial densities should be
                        phi_SI(0) = p0 * (1 - p0) * <k>
                        phi_SS(0) = (1 - p0) * (1 - p0) * <k>
    """
    distribution = power_law_degree_distribution(
        exponent=2.5,
        k_min=1,
        k_max=10,
    )
    layout = AMEStateLayout(distribution)

    p0 = 0.3
    s0, _ = independent_bernoulli_initial_conditions(layout, p0=p0)

    phi_SI_0 = np.sum(layout.degree_weights * layout.infected_neighbours * s0)
    phi_SS_0 = np.sum(layout.degree_weights * layout.susceptible_neighbours * s0)

    expected_phi_SI_0 = distribution.mean_degree * p0 * (1.0 - p0)
    expected_phi_SS_0 = distribution.mean_degree * (1.0 - p0) ** 2

    np.testing.assert_allclose(phi_SI_0, expected_phi_SI_0)
    np.testing.assert_allclose(phi_SS_0, expected_phi_SS_0)


def test_fully_susceptible_initial_conditions() -> None:
    """
    Test that the initial conditions are correct for p0 = 0.
    In this case, all i0 entries should be zero, and, for each degree k,
    only the s0 entry corresponding to m=0 should be equal to 1.0
    """
    distribution = k_regular_degree_distribution(
        regular_degree=4,
    )
    layout = AMEStateLayout(distribution)

    s0, i0 = independent_bernoulli_initial_conditions(layout, p0=0.0)

    np.testing.assert_allclose(i0, 0.0)
    np.testing.assert_allclose(s0[layout.infected_neighbours == 0], 1.0)
    np.testing.assert_allclose(s0[layout.infected_neighbours > 0], 0.0)


def test_fully_infected_initial_conditions() -> None:
    """
    Test that the initial conditions are correct for p0 = 1.
    In this case, all s0 entries should be zero, and, for each degree k,
    only the i0 entry corresponding to m=k should be equal to 1.0
    """
    distribution = k_regular_degree_distribution(
        regular_degree=4,
    )
    layout = AMEStateLayout(distribution)

    s0, i0 = independent_bernoulli_initial_conditions(layout, p0=1.0)

    all_infected_mask = layout.infected_neighbours == layout.degrees

    np.testing.assert_allclose(s0, 0.0)
    np.testing.assert_allclose(i0[all_infected_mask], 1.0)
    np.testing.assert_allclose(i0[~all_infected_mask], 0.0)


@pytest.mark.parametrize(
    "p0",
    [
        -0.1,
        1.1,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_invalid_initial_infection_probability_raises(
    p0: float,
) -> None:
    distribution = k_regular_degree_distribution(
        regular_degree=4,
    )
    layout = AMEStateLayout(distribution)

    with pytest.raises(
        ValueError,
        match="p0 must be finite and lie in",
    ):
        independent_bernoulli_initial_conditions(
            layout,
            p0,
        )
