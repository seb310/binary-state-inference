"""
Module containing functions used to generate random graphs via
the configuration model.
"""

import networkx as nx
import numpy as np
from graph_tool import seed_rng
from graph_tool.generation import random_graph

from bsinference.ame import DegreeDistribution


def sample_configuration_model_graph(
    distribution: DegreeDistribution,
    n_nodes: int,
    *,
    seed: int | None = None,
    n_iter: int = 100,
) -> nx.Graph:
    """
    Sample a random graph from the configuration model given a degree
    distribution.

    Parameters
    ----------
    distribution : DegreeDistribution
        The degree distribution to sample from.
    n_nodes : int
        The number of nodes in the graph.
    seed : int | None, optional
        The random seed for reproducibility. If None, a random seed is
        used.
    n_iter : int, optional
        The number of iterations for the configuration model algorithm.
        Default is 100.

    Returns
    -------
    nx.Graph
        A simple undirected random graph sampled from the configuration model
        with the specified degree distribution.
    """
    # Validate number of nodes is a positive integer
    if not isinstance(n_nodes, (int, np.integer)) or n_nodes <= 0:
        raise ValueError("The number of nodes must be a positive integer.")

    # Validate number of iterations is a positive integer
    if not isinstance(n_iter, (int, np.integer)) or n_iter <= 0:
        raise ValueError("The number of iterations must be a positive integer.")

    # Validate all degrees with positive probability are less than n_nodes
    if any(
        degree >= n_nodes
        for degree, prob in zip(
            distribution.degrees, distribution.probabilities, strict=True
        )
        if prob > 0
    ):
        raise ValueError(
            "All degrees with positive probability must be less than the number of nodes."
        )

    # Define the random number generator
    rng = np.random.default_rng(seed)

    # Set graph-tool seed
    if seed is not None:
        seed_rng(seed)

    # Create a sampler for the degree distribution
    def degree_sampler() -> int:
        return int(rng.choice(distribution.degrees, p=distribution.probabilities))

    # Generate gt graph
    gt_graph = random_graph(
        n_nodes,
        degree_sampler,
        directed=False,
        model="configuration",
        self_loops=False,
        parallel_edges=False,
        n_iter=n_iter,
    )

    # Convert to NetworkX for EoN compatibility
    g_nx = nx.Graph()
    g_nx.add_nodes_from(range(gt_graph.num_vertices()))
    g_nx.add_edges_from(
        (int(edge.source()), int(edge.target())) for edge in gt_graph.edges()
    )

    return g_nx


def largest_connected_component(graph: nx.Graph) -> nx.Graph:
    """
    Return the largest connected component of a graph.

    Parameters
    ----------
    graph : nx.Graph
        The input graph.

    Returns
    -------
    nx.Graph
        The largest connected component of the input graph.
    """
    # Validate graph is not empty
    if graph.number_of_nodes() == 0:
        raise ValueError("graph must contain at least one node.")

    largest_cc = max(nx.connected_components(graph), key=len)
    component = graph.subgraph(largest_cc).copy()

    return nx.convert_node_labels_to_integers(component, ordering="sorted")
