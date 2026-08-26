"""Tests for the degree distributions in the AME model."""

import numpy as np
import pytest
from scipy.stats import poisson

from bsinference.ame.degree_distributions import (
    DegreeDistribution,
    make_degree_distribution,
)


def test_regular_degree_distribution() -> None:
    distribution = make_degree_distribution(
        family="k_regular",
        regular_degree=5,
    )

    np.testing.assert_array_equal(distribution.degrees, [5])
    np.testing.assert_array_equal(distribution.probabilities, [1.0])
    assert distribution.min_degree == 5
    assert distribution.max_degree == 5
    assert distribution.mean_degree == pytest.approx(5.0)


def test_poisson_distribution_is_normalized() -> None:
    distribution = make_degree_distribution(
        family="poisson",
        lam=5.0,
        k_min=3,
        k_max=10,
    )

    np.testing.assert_array_equal(distribution.degrees, np.arange(3, 11))

    assert distribution.probabilities.sum() == pytest.approx(1.0)
    assert np.all(distribution.probabilities >= 0)
    assert np.all(np.isfinite(distribution.probabilities))


def test_poisson_degree_distributions_matches_scipy() -> None:
    degrees = np.arange(2, 7)
    expected = poisson.pmf(degrees, mu=4.0)
    expected /= expected.sum()  # Normalize

    distribution = make_degree_distribution(
        family="poisson",
        lam=4.0,
        k_min=2,
        k_max=6,
    )

    np.testing.assert_allclose(distribution.probabilities, expected, rtol=1e-10)


def test_power_law_distribution_has_expected_ratios() -> None:
    distribution = make_degree_distribution(
        family="power_law",
        exponent=2.0,
        k_min=1,
        k_max=3,
    )

    # Check that the ratios of probabilities match the expected power-law behavior
    assert distribution.probabilities[0] / distribution.probabilities[
        1
    ] == pytest.approx((2 / 1) ** 2)
    assert distribution.probabilities[1] / distribution.probabilities[
        2
    ] == pytest.approx((3 / 2) ** 2)


def test_power_law_accepts_integer_exponent() -> None:
    distribution = make_degree_distribution(
        family="power_law",
        exponent=2,
        k_min=1,
        k_max=5,
    )

    assert np.all(np.isfinite(distribution.probabilities))


def test_invalid_family_raises_error() -> None:
    with pytest.raises(ValueError, match="Unknown model family"):
        make_degree_distribution(family="invalid_family")


@pytest.mark.parametrize(
    "model_name, params",
    [
        ("poisson", {"lam": 0.0}),
        ("poisson", {"lam": -1.0}),
        ("poisson", {"lam": 2.0, "k_min": -1}),
        ("poisson", {"lam": 2.0, "k_min": 5, "k_max": 4}),
        ("k_regular", {"regular_degree": 0}),
        ("power_law", {"exponent": 0.0}),
        ("power_law", {"exponent": -1.0}),
        ("power_law", {"exponent": 2.0, "k_min": 0}),
        ("power_law", {"exponent": 2.0, "k_min": 5, "k_max": 4}),
    ],
)
def test_invalid_parameters_raise_errors(model_name, params) -> None:
    with pytest.raises(ValueError):
        make_degree_distribution(family=model_name, **params)


@pytest.mark.parametrize(
    ("degrees", "probabilities"),
    [
        (np.array([], dtype=int), np.array([], dtype=float)),
        (np.array([1, 2]), np.array([1.0])),
        (np.array([-1, 1]), np.array([0.5, 0.5])),
        (np.array([1.0, 2.0]), np.array([0.5, 0.5])),
        (np.array([2, 1]), np.array([0.5, 0.5])),
        (np.array([1, 1]), np.array([0.5, 0.5])),
        (np.array([1, 2]), np.array([-0.1, 1.1])),
        (np.array([1, 2]), np.array([np.nan, np.nan])),
        (np.array([1, 2]), np.array([0.2, 0.2])),
    ],
)
def test_invalid_degree_distribution_raises(degrees, probabilities):
    with pytest.raises(ValueError):
        DegreeDistribution(
            degrees=degrees,
            probabilities=probabilities,
        )


def test_degree_distribution_properties():
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.25, 0.75]),
    )

    assert distribution.min_degree == 1
    assert distribution.max_degree == 3
    assert distribution.mean_degree == pytest.approx(2.5)
