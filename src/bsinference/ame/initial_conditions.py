"""Initial conditions for neighbourhood-resolved AME systems."""

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

from bsinference.ame.state import AMEStateLayout


def independent_bernoulli_initial_conditions(
    layout: AMEStateLayout,
    p0: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Construct AME initial conditions under independent infection.

    Parameters
    ----------
    layout : AMEStateLayout
        The AME state layout for which to construct initial conditions.
    p0 : float
        The initial infection probability for each node.

    Returns
    -------
    s0 : NDArray[np.float64]
        Initial conditional fractions s_{k,m}(0) =
        Pr(S, M=m | K=k).

    i0 : NDArray[np.float64]
        Initial conditional fractions i_{k,m}(0) =
        Pr(I, M=m | K=k).

    Raises
    ------
    ValueError
        If ``p0`` is not finite or lies outside ``[0, 1]``.
    """
    if not np.isfinite(p0) or not 0.0 <= p0 <= 1.0:
        raise ValueError("p0 must be finite and lie in [0, 1].")

    neighbourhood_probabilities = binom.pmf(
        layout.infected_neighbours,
        layout.degrees,
        p0,
    )

    s0 = (1.0 - p0) * neighbourhood_probabilities
    i0 = p0 * neighbourhood_probabilities

    return s0, i0
