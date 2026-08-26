"""Tests for reduced LNA coefficient models."""

import numpy as np
import pytest
from scipy.stats import binom

from bsinference.ame.degree_distributions import DegreeDistribution
from bsinference.ame.models import SISDynamics
from bsinference.ame.observables import ReducedAMETrajectory, reduce_ame_trajectory
from bsinference.ame.solver import AMETrajectory
from bsinference.ame.state import AMEStateLayout
from bsinference.lna.degree_factors import compute_sis_degree_factors
from bsinference.lna.diffusion import sis_reduced_diffusion
from bsinference.lna.jacobian import sis_reduced_jacobian
from bsinference.lna.models import SISReducedLNA


def _make_degree_dependent_trajectory(
    layout: AMEStateLayout,
) -> AMETrajectory:
    """Construct a two-time trajectory with changing degree composition."""
    times = np.array([0.0, 1.0], dtype=np.float64)
    state_0 = np.zeros((len(times), layout.n_states), dtype=np.float64)
    state_1 = np.zeros_like(state_0)
    infection_probabilities = np.array([[0.2, 0.7], [0.8, 0.1]])

    for time_index, probabilities_by_degree in enumerate(infection_probabilities):
        neighbour_infection_probability = (
            np.sum(
                layout.distribution.degrees
                * layout.distribution.probabilities
                * probabilities_by_degree
            )
            / layout.distribution.mean_degree
        )

        for degree, infection_probability in zip(
            layout.distribution.degrees,
            probabilities_by_degree,
            strict=True,
        ):
            degree_mask = layout.degrees == degree
            neighbourhood_probabilities = binom.pmf(
                layout.infected_neighbours[degree_mask],
                degree,
                neighbour_infection_probability,
            )
            state_0[time_index, degree_mask] = (
                1.0 - infection_probability
            ) * neighbourhood_probabilities
            state_1[time_index, degree_mask] = (
                infection_probability * neighbourhood_probabilities
            )

    return AMETrajectory(times=times, state_0=state_0, state_1=state_1)


def test_sis_reduced_lna_matches_pointwise_coefficients() -> None:
    """Test trajectory coefficients against the pointwise SIS functions."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.4, 0.6]),
    )
    layout = AMEStateLayout(distribution)
    trajectory = _make_degree_dependent_trajectory(layout)
    reduced_trajectory = reduce_ame_trajectory(trajectory, layout)
    dynamics = SISDynamics(beta=0.5, gamma=0.25)
    model = SISReducedLNA(dynamics=dynamics)

    actual_jacobian, actual_diffusion = model.compute_coefficients(
        trajectory=trajectory,
        layout=layout,
        reduced_trajectory=reduced_trajectory,
    )

    factors = compute_sis_degree_factors(trajectory, layout)
    expected_jacobian = np.empty_like(actual_jacobian)
    expected_diffusion = np.empty_like(actual_diffusion)
    for index, state in enumerate(reduced_trajectory.state):
        expected_jacobian[index] = sis_reduced_jacobian(
            state,
            dynamics,
            kappa_s2=factors.kappa_s2[index],
        )
        expected_diffusion[index] = sis_reduced_diffusion(
            state,
            dynamics,
            mean_degree=distribution.mean_degree,
            kappa_s2=factors.kappa_s2[index],
            kappa_s3=factors.kappa_s3[index],
            kappa_i2=factors.kappa_i2[index],
        )

    assert not np.isclose(factors.kappa_s2[0], factors.kappa_s2[1])
    assert actual_jacobian.shape == (2, 3, 3)
    assert actual_diffusion.shape == (2, 3, 3)
    assert actual_jacobian.dtype == np.float64
    assert actual_diffusion.dtype == np.float64
    np.testing.assert_allclose(actual_jacobian, expected_jacobian)
    np.testing.assert_allclose(actual_diffusion, expected_diffusion)


def test_sis_reduced_lna_handles_population_boundaries() -> None:
    """Test coefficient trajectories at all-susceptible and all-infected states."""
    distribution = DegreeDistribution(
        degrees=np.array([4]),
        probabilities=np.array([1.0]),
    )
    layout = AMEStateLayout(distribution)
    trajectory = AMETrajectory(
        times=np.array([0.0, 1.0]),
        state_0=np.array(
            [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]],
        ),
        state_1=np.array(
            [[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]],
        ),
    )
    reduced_trajectory = reduce_ame_trajectory(trajectory, layout)
    model = SISReducedLNA(dynamics=SISDynamics(beta=0.5, gamma=0.25))

    jacobian, diffusion = model.compute_coefficients(
        trajectory,
        layout,
        reduced_trajectory,
    )

    expected_jacobian = np.array(
        [
            [[-0.25, -0.5, 0.0], [0.0, 0.25, -0.25], [0.0, -2.5, 0.0]],
            [[-0.25, 0.0, 0.0], [0.0, -0.75, -0.25], [0.0, 0.5, 0.0]],
        ],
    )
    expected_diffusion = np.array(
        [
            np.zeros((3, 3)),
            [[0.25, 1.0, 0.0], [1.0, 4.0, 0.0], [0.0, 0.0, 0.0]],
        ],
    )

    np.testing.assert_allclose(jacobian, expected_jacobian)
    np.testing.assert_allclose(diffusion, expected_diffusion)
    assert np.all(np.isfinite(jacobian))
    assert np.all(np.isfinite(diffusion))


def test_sis_reduced_lna_rejects_misaligned_reduced_times() -> None:
    """Test that full and reduced trajectories must use identical times."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.4, 0.6]),
    )
    layout = AMEStateLayout(distribution)
    trajectory = _make_degree_dependent_trajectory(layout)
    reduced = reduce_ame_trajectory(trajectory, layout)
    misaligned = ReducedAMETrajectory(
        times=np.array([0.0, 2.0]),
        susceptible=reduced.susceptible,
        susceptible_infected=reduced.susceptible_infected,
        susceptible_susceptible=reduced.susceptible_susceptible,
    )
    model = SISReducedLNA(dynamics=SISDynamics(beta=0.5, gamma=0.25))

    with pytest.raises(ValueError, match="identical times"):
        model.compute_coefficients(trajectory, layout, misaligned)


def test_sis_reduced_lna_rejects_wrong_reduced_state_shape() -> None:
    """Test that the reduced state must contain one row per full time point."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.4, 0.6]),
    )
    layout = AMEStateLayout(distribution)
    trajectory = _make_degree_dependent_trajectory(layout)
    reduced = reduce_ame_trajectory(trajectory, layout)
    malformed = ReducedAMETrajectory(
        times=trajectory.times,
        susceptible=reduced.susceptible[:1],
        susceptible_infected=reduced.susceptible_infected[:1],
        susceptible_susceptible=reduced.susceptible_susceptible[:1],
    )
    model = SISReducedLNA(dynamics=SISDynamics(beta=0.5, gamma=0.25))

    with pytest.raises(ValueError, match=r"shape \(2, 3\)"):
        model.compute_coefficients(trajectory, layout, malformed)
