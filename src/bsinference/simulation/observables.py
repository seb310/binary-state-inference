"""Module for computing observables in network simulations."""

from collections.abc import Collection, Hashable

import networkx as nx
import numpy as np
from numpy.typing import NDArray


def reduced_binary_state(
    graph: nx.Graph,
    state_1_nodes: Collection[Hashable],
) -> NDArray[np.float64]:
    """
    Compute the reduced binary state of a graph given a set of nodes in state 1.

    Parameters
    ----------
    graph : nx.Graph
        The graph for which to compute the reduced binary state.
    state_1_nodes : Collection[Hashable]
        A collection of nodes in the graph that are in state 1.

    Returns
    -------
    NDArray[np.float64]
        A numpy array containing the reduced binary state of the graph, with
        the following components:
        - The fraction of nodes in state 0 (susceptible).
        - Number of edges connecting nodes in state 0 to nodes in state 1
          (susceptible-infected edges) rescaled by N.
        - Number of half-edges connecting nodes in state 0 to other nodes in
          state 0 (susceptible-susceptible half-edges) rescaled by N.
    """
    # Validate graph is not empty
    if graph.number_of_nodes() == 0:
        raise ValueError("graph must contain at least one node.")

    # Validate that the graph is undirected
    if graph.is_directed():
        raise ValueError("graph must be undirected.")

    state_1 = set(state_1_nodes)

    # Validate that state_1_nodes belong to the graph
    if not state_1.issubset(graph):
        raise ValueError("All state-1 nodes must belong to the graph.")

    N = graph.number_of_nodes()

    n_susceptible = N - len(state_1)
    n_si_edges = 0
    n_ss_half_edges = 0

    for node_u, node_v in graph.edges:
        u_infected = node_u in state_1
        v_infected = node_v in state_1

        if u_infected != v_infected:
            n_si_edges += 1
        elif not u_infected:
            n_ss_half_edges += 2

    return np.array(
        [
            n_susceptible / N,
            n_si_edges / N,
            n_ss_half_edges / N,
        ],
        dtype=np.float64,
    )
