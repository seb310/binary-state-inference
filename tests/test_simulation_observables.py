"""Tests for reduced observables of binary-state network simulations."""

import numpy as np
import pytest

nx = pytest.importorskip("networkx")
pytest.importorskip("graph_tool")

# This import must follow the optional-dependency checks above.
from bsinference.simulation.observables import reduced_binary_state  # noqa: E402


def test_reduced_binary_state_counts_nodes_edges_and_half_edges() -> None:
    """The result should follow the project ordering and counting convention."""
    graph = nx.Graph()
    graph.add_nodes_from(["a", "b", "c", "isolated"])
    graph.add_edges_from([("a", "b"), ("b", "c")])

    state = reduced_binary_state(graph, state_1_nodes={"c"})

    expected = np.array(
        [
            3.0 / 4.0,
            1.0 / 4.0,
            2.0 / 4.0,
        ]
    )
    np.testing.assert_allclose(state, expected)


def test_reduced_binary_state_handles_boundary_states() -> None:
    """Fully state-0 and fully state-1 configurations should be analytical."""
    graph = nx.path_graph(3)

    fully_state_0 = reduced_binary_state(graph, state_1_nodes=set())
    fully_state_1 = reduced_binary_state(graph, state_1_nodes=set(graph))

    np.testing.assert_allclose(fully_state_0, [1.0, 0.0, 4.0 / 3.0])
    np.testing.assert_allclose(fully_state_1, [0.0, 0.0, 0.0])


def test_reduced_binary_state_rejects_empty_graph() -> None:
    """Reduced densities are undefined for an empty graph."""
    with pytest.raises(ValueError, match="at least one node"):
        reduced_binary_state(nx.Graph(), state_1_nodes=set())


def test_reduced_binary_state_rejects_directed_graph() -> None:
    """The reduced edge-counting convention assumes an undirected graph."""
    graph = nx.DiGraph([(0, 1)])

    with pytest.raises(ValueError, match="undirected"):
        reduced_binary_state(graph, state_1_nodes={1})


def test_reduced_binary_state_rejects_unknown_state_1_node() -> None:
    """Every supplied state-1 label must belong to the evaluated graph."""
    graph = nx.path_graph(3)

    with pytest.raises(ValueError, match="belong to the graph"):
        reduced_binary_state(graph, state_1_nodes={1, 10})
