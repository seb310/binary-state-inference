"""Tests for the neighbourhood-resolved AME state layout."""

import numpy as np

from bsinference.ame.degree_distributions import (
    DegreeDistribution,
    k_regular_degree_distribution,
)
from bsinference.ame.state import AMEStateLayout


def test_degree_two_regular_layout() -> None:
    """Test the neighbourhood layout for a 2-regular graph."""
    distribution = k_regular_degree_distribution(
        regular_degree=2,
    )
    layout = AMEStateLayout(distribution)

    expected_states = np.array(
        [
            [2, 0],
            [2, 1],
            [2, 2],
        ]
    )
    expected_degrees = np.array([2, 2, 2])
    expected_infected_neighbours = np.array([0, 1, 2])
    expected_susceptible_neighbours = np.array([2, 1, 0])
    expected_lower_m_index = np.array([-1, 0, 1])
    expected_higher_m_index = np.array([1, 2, -1])
    expected_has_lower_m = np.array([False, True, True])
    expected_has_higher_m = np.array([True, True, False])
    expected_degree_weights = np.array([1.0, 1.0, 1.0])

    assert layout.n_states == 3

    np.testing.assert_array_equal(
        layout.states,
        expected_states,
    )
    np.testing.assert_array_equal(
        layout.degrees,
        expected_degrees,
    )
    np.testing.assert_array_equal(
        layout.infected_neighbours,
        expected_infected_neighbours,
    )
    np.testing.assert_array_equal(
        layout.susceptible_neighbours,
        expected_susceptible_neighbours,
    )
    np.testing.assert_array_equal(
        layout.lower_m_index,
        expected_lower_m_index,
    )
    np.testing.assert_array_equal(
        layout.higher_m_index,
        expected_higher_m_index,
    )
    np.testing.assert_array_equal(
        layout.has_lower_m,
        expected_has_lower_m,
    )
    np.testing.assert_array_equal(
        layout.has_higher_m,
        expected_has_higher_m,
    )
    np.testing.assert_allclose(
        layout.degree_weights,
        expected_degree_weights,
    )


def test_noncontiguous_degree_support() -> None:
    """Test a neighbourhood layout with noncontiguous degree support."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.25, 0.75]),
    )

    layout = AMEStateLayout(distribution)

    expected_states = np.array(
        [
            [1, 0],
            [1, 1],
            [3, 0],
            [3, 1],
            [3, 2],
            [3, 3],
        ]
    )
    expected_lower_m_index = np.array([-1, 0, -1, 2, 3, 4])
    expected_higher_m_index = np.array([1, -1, 3, 4, 5, -1])
    expected_has_lower_m = np.array([False, True, False, True, True, True])
    expected_has_higher_m = np.array([True, False, True, True, True, False])
    expected_degree_weights = np.array([0.25, 0.25, 0.75, 0.75, 0.75, 0.75])

    assert layout.n_states == 6

    np.testing.assert_array_equal(
        layout.states,
        expected_states,
    )
    np.testing.assert_array_equal(
        layout.lower_m_index,
        expected_lower_m_index,
    )
    np.testing.assert_array_equal(
        layout.higher_m_index,
        expected_higher_m_index,
    )
    np.testing.assert_array_equal(
        layout.has_lower_m,
        expected_has_lower_m,
    )
    np.testing.assert_array_equal(
        layout.has_higher_m,
        expected_has_higher_m,
    )
    np.testing.assert_allclose(
        layout.degree_weights,
        expected_degree_weights,
    )


def test_degree_zero_boundary() -> None:
    """Test the neighbourhood layout for a degree-zero node."""
    distribution = DegreeDistribution(
        degrees=np.array([0]),
        probabilities=np.array([1.0]),
    )

    layout = AMEStateLayout(distribution)

    expected_states = np.array([[0, 0]])
    expected_degrees = np.array([0])
    expected_infected_neighbours = np.array([0])
    expected_susceptible_neighbours = np.array([0])
    expected_lower_m_index = np.array([-1])
    expected_higher_m_index = np.array([-1])
    expected_has_lower_m = np.array([False])
    expected_has_higher_m = np.array([False])
    expected_degree_weights = np.array([1.0])

    assert layout.n_states == 1

    np.testing.assert_array_equal(
        layout.states,
        expected_states,
    )
    np.testing.assert_array_equal(
        layout.degrees,
        expected_degrees,
    )
    np.testing.assert_array_equal(
        layout.infected_neighbours,
        expected_infected_neighbours,
    )
    np.testing.assert_array_equal(
        layout.susceptible_neighbours,
        expected_susceptible_neighbours,
    )
    np.testing.assert_array_equal(
        layout.lower_m_index,
        expected_lower_m_index,
    )
    np.testing.assert_array_equal(
        layout.higher_m_index,
        expected_higher_m_index,
    )
    np.testing.assert_array_equal(
        layout.has_lower_m,
        expected_has_lower_m,
    )
    np.testing.assert_array_equal(
        layout.has_higher_m,
        expected_has_higher_m,
    )
    np.testing.assert_allclose(
        layout.degree_weights,
        expected_degree_weights,
    )
