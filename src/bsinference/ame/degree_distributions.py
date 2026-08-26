"""Module containing functions for computing degree distributions of graphs."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import poisson


@dataclass(frozen=True)
class DegreeDistribution:
    """
    Class representing a degree distribution of a graph.

    Attributes
    ----------
    degrees : NDArray[np.int_]
        Array of degrees in the distribution, sorted in ascending order.
    probabilities : NDArray[np.float64]
        Array of probabilities corresponding to each degree.

    Properties
    ----------
    min_degree: int
        Returns the minimum degree represented in the distribution.
    max_degree: int
        Returns the maximum degree represented in the distribution.
    mean_degree: float
        Returns the mean degree of the distribution.
    """

    degrees: NDArray[np.int_]
    probabilities: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.degrees.ndim != 1:
            raise ValueError("Degrees must be a one-dimensional array.")
        if self.probabilities.ndim != 1:
            raise ValueError("Probabilities must be a one-dimensional array.")
        if len(self.degrees) != len(self.probabilities):
            raise ValueError("Degrees and probabilities must have the same length.")
        if len(self.degrees) == 0:
            raise ValueError("Degrees and probabilities cannot be empty.")
        if np.any(self.degrees < 0):
            raise ValueError("Degrees must be non-negative.")
        if np.any(self.probabilities < 0):
            raise ValueError("Probabilities must be non-negative.")
        if np.any(self.probabilities > 1):
            raise ValueError("Probabilities must be less than or equal to 1.")
        if np.any(np.diff(self.degrees) <= 0):
            raise ValueError("Degrees must be strictly increasing.")
        if not np.all(np.isfinite(self.probabilities)):
            raise ValueError("Probabilities must be finite.")
        if not np.isclose(np.sum(self.probabilities), 1):
            raise ValueError("Probabilities must sum to 1.")
        if not np.issubdtype(self.degrees.dtype, np.integer):
            raise ValueError("Degrees must have an integer dtype.")

    @property
    def min_degree(self) -> int:
        """Return the minimum degree represented in the distribution."""
        return int(self.degrees[0])

    @property
    def max_degree(self) -> int:
        """Return the maximum degree represented in the distribution."""
        return int(self.degrees[-1])

    @property
    def mean_degree(self) -> float:
        """Return the mean degree of the distribution."""
        return float(np.dot(self.degrees, self.probabilities))


def make_degree_distribution(family: str, **params) -> DegreeDistribution:
    """
    Generate a degree distribution for a given distribution family and parameters.

    Parameters
    ----------
    family : str
        The name of the degree distribution family.
    **params
        Keyword arguments specific to the chosen distribution family.

    Returns
    -------
    DegreeDistribution
        An object containing the degrees and their associated probabilities.

    Raises
    ------
    ValueError
        If the provided model family is not recognized.
    """

    if family == "poisson":
        return poisson_degree_distribution(**params)
    if family == "k_regular":
        return k_regular_degree_distribution(**params)
    if family == "power_law":
        return power_law_degree_distribution(**params)

    raise ValueError(f"Unknown model family: {family}")


def poisson_degree_distribution(
    lam: float, k_min: int = 0, k_max: int = 20
) -> DegreeDistribution:
    """
    Generate a truncated Poisson degree distribution.

    Parameters
    ----------
    lam : float
        Rate parameter of the untruncated Poisson distribution.
    k_min : int, optional
        Minimum degree to consider (default is 0).
    k_max : int, optional
        Maximum degree to consider (default is 20).

    Returns
    -------
    DegreeDistribution
        An object containing the degrees and their associated probabilities.

    Raises
    ------
    ValueError
        If lam is not positive and finite, or if k_min or k_max are negative,
        or if k_min is greater than k_max, or if the retained probability mass
        is not positive and finite.
    """
    # Consistency checks
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("lam must be positive and finite.")
    if k_min < 0 or k_max < 0:
        raise ValueError("k_min and k_max must be non-negative.")
    if k_min > k_max:
        raise ValueError("k_min must be less than or equal to k_max.")

    # Generate the degree values
    degrees = np.arange(k_min, k_max + 1)

    # Compute the Poisson probabilities
    Pk = poisson.pmf(degrees, mu=lam)
    mass = Pk.sum()

    if not np.isfinite(mass) or mass <= 0:
        raise ValueError(
            "Retained Poisson probability mass must be positive and finite."
        )

    Pk /= mass  # Normalize the probabilities

    # Return DegreeDistribution object
    return DegreeDistribution(degrees=degrees, probabilities=Pk)


def k_regular_degree_distribution(regular_degree: int) -> DegreeDistribution:
    """
    Generate a degree distribution for a k-regular graph.

    Parameters
    ----------
    regular_degree : int
        The degree of each node in the k-regular graph.

    Returns
    -------
    DegreeDistribution
        An object containing the degrees and their associated probabilities.

    Raises
    ------
    ValueError
        If the regular degree is less than 1.
    """
    if regular_degree < 1:
        raise ValueError("Regular degree must be >= 1.")

    degrees = np.array([regular_degree])
    Pk = np.array([1.0])  # All nodes have the same degree

    return DegreeDistribution(degrees=degrees, probabilities=Pk)


def power_law_degree_distribution(
    exponent: float, k_min: int = 1, k_max: int = 20
) -> DegreeDistribution:
    """
    Generate a truncated power-law degree distribution.

    Parameters
    ----------
    exponent : float
        The exponent of the power-law distribution.
    k_min : int, optional
        Minimum degree to consider (default is 1).
    k_max : int, optional
        Maximum degree to consider (default is 20).

    Returns
    -------
    DegreeDistribution
        An object containing the degrees and their associated probabilities.

    Raises
    ------
    ValueError
        If the exponent is not positive, or if k_min or k_max are negative,
        or if k_min is greater than k_max, or if the retained probability mass
        is not positive and finite.
    """
    # Consistency checks
    if not np.isfinite(exponent) or exponent <= 0:
        raise ValueError("Exponent must be positive and finite.")
    if k_min < 1 or k_max < 1:
        raise ValueError("k_min and k_max must be >= 1.")
    if k_min > k_max:
        raise ValueError("k_min must be less than or equal to k_max.")

    # Generate the degree values
    degrees = np.arange(k_min, k_max + 1)

    # Compute the power-law probabilities
    Pk = degrees.astype(np.float64) ** (-exponent)
    mass = Pk.sum()

    if not np.isfinite(mass) or mass <= 0:
        raise ValueError(
            "Retained power-law probability mass must be positive and finite."
        )

    Pk /= mass  # Normalize the probabilities

    return DegreeDistribution(degrees=degrees, probabilities=Pk)
