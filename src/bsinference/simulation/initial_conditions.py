"""Module for constructing initial conditions for binary-state simulations."""

from collections.abc import Hashable

import networkx as nx
import numpy as np


def sample_bernoulli_state_1_nodes(
    graph: nx.Graph,
    probability: float,
    *,
    rng: np.random.Generator,
) -> set[Hashable]:
    """
    Sample a set of nodes in state 1 according to independent Bernoulli trials.

    Parameters
    ----------
    graph : nx.Graph
        The input graph from which to sample nodes.
    probability : float
        The probability of each node being in state 1.
    rng : np.random.Generator
        A random number generator for reproducibility.

    Returns
    -------
    set[Hashable]
        A set of node labels corresponding to the sampled nodes in state 1.
    """
    # Validate that the graph is not empty
    if graph.number_of_nodes() == 0:
        raise ValueError("graph must contain at least one node.")

    # Validate that the probability is finite and between 0 and 1
    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be finite and between 0 and 1.")

    # Build a boolean mask for each node
    selected = rng.random(graph.number_of_nodes()) < probability

    # Return the set of nodes corresponding to the selected mask
    return {
        node
        for node, is_state_1 in zip(graph.nodes, selected, strict=True)
        if is_state_1
    }
