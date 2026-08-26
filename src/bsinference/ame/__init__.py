"""Approximate master-equation tools for binary-state models."""

from bsinference.ame.degree_distributions import (
    DegreeDistribution,
    k_regular_degree_distribution,
    make_degree_distribution,
    poisson_degree_distribution,
    power_law_degree_distribution,
)
from bsinference.ame.initial_conditions import (
    independent_bernoulli_initial_conditions,
)
from bsinference.ame.models import (
    BinaryStateDynamics,
    NodeTransitionRates,
    SISDynamics,
)
from bsinference.ame.observables import (
    ReducedAMETrajectory,
    reduce_ame_trajectory,
)
from bsinference.ame.solver import AMETrajectory, solve_ame
from bsinference.ame.state import AMEStateLayout

__all__ = [
    "DegreeDistribution",
    "k_regular_degree_distribution",
    "make_degree_distribution",
    "poisson_degree_distribution",
    "power_law_degree_distribution",
    "AMEStateLayout",
    "BinaryStateDynamics",
    "NodeTransitionRates",
    "SISDynamics",
    "independent_bernoulli_initial_conditions",
    "AMETrajectory",
    "solve_ame",
    "ReducedAMETrajectory",
    "reduce_ame_trajectory",
]
