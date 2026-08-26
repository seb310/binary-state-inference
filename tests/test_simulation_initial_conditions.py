"""Tests for binary-state simulation initial conditions."""

import numpy as np
import pytest

nx = pytest.importorskip("networkx")
pytest.importorskip("graph_tool")

# This import must follow the optional-dependency checks above.
from bsinference.simulation.initial_conditions import (  # noqa: E402
    sample_bernoulli_state_1_nodes,
)


def test_bernoulli_sampling_respects_boundary_probabilities() -> None:
    """Probabilities zero and one should select no nodes and all nodes."""
    graph = nx.path_graph(["a", "b", "c", "d"])

    state_1_at_zero = sample_bernoulli_state_1_nodes(
        graph,
        probability=0.0,
        rng=np.random.default_rng(1),
    )
    state_1_at_one = sample_bernoulli_state_1_nodes(
        graph,
        probability=1.0,
        rng=np.random.default_rng(1),
    )

    assert state_1_at_zero == set()
    assert state_1_at_one == set(graph.nodes)


def test_bernoulli_sampling_is_reproducible() -> None:
    """Equivalent seeded generators should produce the same node set."""
    graph = nx.path_graph(20)

    first = sample_bernoulli_state_1_nodes(
        graph,
        probability=0.35,
        rng=np.random.default_rng(42),
    )
    second = sample_bernoulli_state_1_nodes(
        graph,
        probability=0.35,
        rng=np.random.default_rng(42),
    )

    assert first == second
    assert first.issubset(graph)


def test_bernoulli_sampling_rejects_empty_graph() -> None:
    """Node states cannot be sampled from an empty graph."""
    with pytest.raises(ValueError, match="at least one node"):
        sample_bernoulli_state_1_nodes(
            nx.Graph(),
            probability=0.5,
            rng=np.random.default_rng(1),
        )


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, np.nan, np.inf, -np.inf],
)
def test_bernoulli_sampling_rejects_invalid_probability(
    probability: float,
) -> None:
    """The Bernoulli probability must be finite and lie in [0, 1]."""
    with pytest.raises(ValueError, match="finite and between 0 and 1"):
        sample_bernoulli_state_1_nodes(
            nx.path_graph(3),
            probability=probability,
            rng=np.random.default_rng(1),
        )
