"""Tests for configuration-model graph generation utilities."""

import numpy as np
import pytest

nx = pytest.importorskip("networkx")
pytest.importorskip("graph_tool")

# These imports must follow the optional-dependency checks above.
from bsinference.ame import (  # noqa: E402
    DegreeDistribution,
    k_regular_degree_distribution,
)
from bsinference.simulation import (  # noqa: E402
    largest_connected_component,
    sample_configuration_model_graph,
)


def _undirected_edges(graph: nx.Graph) -> set[tuple[int, int]]:
    """Return graph edges with deterministically ordered endpoints."""
    return {tuple(sorted(edge)) for edge in graph.edges()}


def test_sample_configuration_model_graph_preserves_regular_degrees() -> None:
    """A regular target distribution should produce a simple regular graph."""
    distribution = k_regular_degree_distribution(3)

    graph = sample_configuration_model_graph(
        distribution,
        n_nodes=30,
        seed=17,
        n_iter=10,
    )

    assert isinstance(graph, nx.Graph)
    assert not graph.is_directed()
    assert not graph.is_multigraph()
    assert nx.number_of_selfloops(graph) == 0
    assert set(graph.nodes()) == set(range(30))
    assert graph.number_of_edges() == 45
    assert set(dict(graph.degree()).values()) == {3}


def test_sample_configuration_model_graph_is_reproducible() -> None:
    """The seed should control both degree sampling and edge rewiring."""
    distribution = DegreeDistribution(
        degrees=np.array([2, 4]),
        probabilities=np.array([0.4, 0.6]),
    )

    first = sample_configuration_model_graph(
        distribution,
        n_nodes=30,
        seed=123,
        n_iter=10,
    )
    second = sample_configuration_model_graph(
        distribution,
        n_nodes=30,
        seed=123,
        n_iter=10,
    )

    assert _undirected_edges(first) == _undirected_edges(second)
    assert dict(first.degree()) == dict(second.degree())
    assert set(dict(first.degree()).values()) <= {2, 4}


def test_sample_configuration_model_graph_preserves_isolated_nodes() -> None:
    """Conversion to NetworkX should retain vertices absent from the edge list."""
    distribution = DegreeDistribution(
        degrees=np.array([0]),
        probabilities=np.array([1.0]),
    )

    graph = sample_configuration_model_graph(
        distribution,
        n_nodes=5,
        seed=7,
        n_iter=1,
    )

    assert set(graph.nodes()) == set(range(5))
    assert graph.number_of_edges() == 0


@pytest.mark.parametrize("n_nodes", [0, -1, 1.5, "10", None])
def test_sample_configuration_model_graph_rejects_invalid_node_count(
    n_nodes: object,
) -> None:
    """The requested graph size must be a positive integer."""
    distribution = k_regular_degree_distribution(1)

    with pytest.raises(ValueError, match="positive integer"):
        sample_configuration_model_graph(distribution, n_nodes)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_iter", [0, -1, 1.5, "10", None])
def test_sample_configuration_model_graph_rejects_invalid_iteration_count(
    n_iter: object,
) -> None:
    """The rewiring iteration count must be a positive integer."""
    distribution = k_regular_degree_distribution(1)

    with pytest.raises(ValueError, match="positive integer"):
        sample_configuration_model_graph(
            distribution,
            n_nodes=4,
            n_iter=n_iter,  # type: ignore[arg-type]
        )


def test_sample_configuration_model_graph_rejects_impossible_degrees() -> None:
    """Positive-probability degrees must be valid for a simple graph."""
    distribution = DegreeDistribution(
        degrees=np.array([1, 4]),
        probabilities=np.array([0.0, 1.0]),
    )

    with pytest.raises(ValueError, match="less than the number of nodes"):
        sample_configuration_model_graph(distribution, n_nodes=4)


def test_zero_probability_degree_does_not_restrict_graph_size() -> None:
    """Only degrees with positive probability constrain the graph size."""
    distribution = DegreeDistribution(
        degrees=np.array([0, 4]),
        probabilities=np.array([1.0, 0.0]),
    )

    graph = sample_configuration_model_graph(
        distribution,
        n_nodes=4,
        seed=7,
        n_iter=1,
    )

    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 0


def test_largest_connected_component_returns_relabelled_copy() -> None:
    """The unique largest component should be copied and relabelled from zero."""
    graph = nx.Graph()
    graph.add_edges_from([(2, 4), (4, 7), (10, 11)])
    graph.add_node(20)

    component = largest_connected_component(graph)

    assert set(component.nodes()) == {0, 1, 2}
    assert _undirected_edges(component) == {(0, 1), (1, 2)}
    assert nx.is_connected(component)
    assert set(graph.nodes()) == {2, 4, 7, 10, 11, 20}


def test_largest_connected_component_rejects_empty_graph() -> None:
    """An empty graph has no largest connected component."""
    with pytest.raises(ValueError, match="at least one node"):
        largest_connected_component(nx.Graph())
