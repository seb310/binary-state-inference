"""Initial covariance construction for reduced LNA models."""

import numpy as np
from numpy.typing import NDArray


def zero_initial_covariance(
    dimension: int = 3,
) -> NDArray[np.float64]:
    """
    Deterministic initial covariance matrix in reduced space.
    Returns a zero matrix of shape (dimension, dimension).

    Parameters
    ----------
    dimension : int, optional
        Dimension of the reduced space (default is 3).

    Returns
    -------
    NDArray[np.float64]
        Zero matrix of shape (dimension, dimension).
    """
    # Validate dimension is a positive integer
    if (
        isinstance(dimension, (bool, np.bool_))
        or not isinstance(dimension, (int, np.integer))
        or dimension <= 0
    ):
        raise ValueError("dimension must be a positive integer.")

    return np.zeros((dimension, dimension), dtype=np.float64)


def empirical_initial_covariance(
    reduced_density_samples: NDArray[np.float64],
    population_size: int,
) -> NDArray[np.float64]:
    """
    Compute the unbiased empirical covariance of a number of samples.

    Parameters
    ----------
    reduced_density_samples : NDArray[np.float64]
        Array of independent samples of the initial density in reduced space.
        Has shape (n_samples, n_states), where each row represents one independent
        sample: (S(0), SI(0), SS(0))
    population_size : int
        Total number of nodes in the network (population size).

    Returns
    -------
    NDArray[np.float64]
        Initial fluctuation-scale covariance C0 = N Cov(x(0)), estimated
        from independent reduced-density samples.
    """
    # Validate population_size is a positive integer
    if (
        isinstance(population_size, (bool, np.bool_))
        or not isinstance(population_size, (int, np.integer))
        or population_size <= 0
    ):
        raise ValueError("population_size must be a positive integer.")

    # Validate sample array is 2-D
    if reduced_density_samples.ndim != 2:
        raise ValueError(
            "reduced_density_samples must be a 2-D array of shape (n_samples, n_states)"
        )

    # Validate sample array has at least 2 samples
    if reduced_density_samples.shape[0] < 2:
        raise ValueError(
            "reduced_density_samples must have at least 2 samples to compute covariance"
        )

    # Validate samples contain at least 1 state variable
    if reduced_density_samples.shape[1] < 1:
        raise ValueError(
            "reduced_density_samples must contain at least 1 state variable"
        )

    # Validate finite sample values
    if not np.isfinite(reduced_density_samples).all():
        raise ValueError("reduced_density_samples must contain finite values only")

    # Enforce float64 data type
    samples = np.asarray(reduced_density_samples, dtype=np.float64)

    # Extract number of samples
    n_samples = len(samples)

    # Centre the samples
    centred_samples = samples - np.mean(
        samples,
        axis=0,
    )

    # Compute unbiased empirical covariance
    covariance = (
        population_size * (centred_samples.T @ centred_samples) / (n_samples - 1)
    )

    return 0.5 * (covariance + covariance.T)
