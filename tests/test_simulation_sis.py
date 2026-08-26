"""Tests for stochastic SIS simulation trajectories and sampling."""

import numpy as np
import pytest

nx = pytest.importorskip("networkx")
pytest.importorskip("graph_tool")
pytest.importorskip("EoN")

# These imports must follow the optional-dependency checks above.
import bsinference.simulation.sis as sis_module  # noqa: E402
from bsinference.simulation.sis import (  # noqa: E402
    SISEnsemble,
    SISEventTrajectory,
    SISSampledTrajectory,
    _sample_piecewise_constant,
    sample_sis_trajectory,
    simulate_sis,
    simulate_sis_ensemble,
)


def _ensemble() -> SISEnsemble:
    """Construct a valid two-realisation SIS ensemble."""
    return SISEnsemble(
        times=np.array([0.0, 0.5, 1.0]),
        susceptible_fraction=np.array(
            [
                [0.8, 0.7, 0.6],
                [0.6, 0.5, 0.7],
            ]
        ),
        initial_reduced_states=np.array(
            [
                [0.8, 0.2, 1.0],
                [0.6, 0.3, 0.7],
            ]
        ),
    )


def _event_trajectory() -> SISEventTrajectory:
    """Construct a valid event trajectory for sampling tests."""
    return SISEventTrajectory(
        times=np.array([0.0, 0.4, 1.1]),
        susceptible=np.array([90, 89, 90], dtype=np.int64),
        infected=np.array([10, 11, 10], dtype=np.int64),
        simulation_end_time=2.0,
    )


def test_sis_ensemble_accepts_aligned_trajectory_matrices() -> None:
    """A valid ensemble should retain its common grid and realisation axes."""
    ensemble = _ensemble()

    assert ensemble.times.shape == (3,)
    assert ensemble.susceptible_fraction.shape == (2, 3)
    assert ensemble.initial_reduced_states.shape == (2, 3)


@pytest.mark.parametrize(
    ("times", "match"),
    [
        (np.array([], dtype=np.float64), "cannot be empty"),
        (np.array([0.0, np.nan]), "finite values"),
        (np.array([0.0, 0.0]), "strictly increasing"),
    ],
)
def test_sis_ensemble_rejects_invalid_times(
    times: np.ndarray,
    match: str,
) -> None:
    """The common ensemble grid must be non-empty, finite and ordered."""
    with pytest.raises(ValueError, match=match):
        SISEnsemble(
            times=times,
            susceptible_fraction=np.full((2, len(times)), 0.5),
            initial_reduced_states=np.full((2, 3), 0.5),
        )


@pytest.mark.parametrize(
    ("susceptible_fraction", "initial_reduced_states", "match"),
    [
        (
            np.array([0.8, 0.7, 0.6]),
            np.full((2, 3), 0.5),
            "susceptible_fraction must be two-dimensional",
        ),
        (
            np.full((2, 2), 0.5),
            np.full((2, 3), 0.5),
            "one column per evaluation time",
        ),
        (
            np.empty((0, 3)),
            np.empty((0, 3)),
            "at least one realisation",
        ),
        (
            np.full((2, 3), 0.5),
            np.full((3, 3), 0.5),
            r"must have shape \(2, 3\)",
        ),
    ],
)
def test_sis_ensemble_rejects_misaligned_matrices(
    susceptible_fraction: np.ndarray,
    initial_reduced_states: np.ndarray,
    match: str,
) -> None:
    """Both ensemble matrices must align with the grid and realisation count."""
    with pytest.raises(ValueError, match=match):
        SISEnsemble(
            times=np.array([0.0, 0.5, 1.0]),
            susceptible_fraction=susceptible_fraction,
            initial_reduced_states=initial_reduced_states,
        )


@pytest.mark.parametrize(
    ("susceptible_fraction", "initial_reduced_states", "match"),
    [
        (
            np.array([[0.5, np.nan, 0.4]]),
            np.array([[0.5, 0.2, 0.8]]),
            "susceptible_fraction must contain only finite values",
        ),
        (
            np.array([[0.5, 1.1, 0.4]]),
            np.array([[0.5, 0.2, 0.8]]),
            "must lie between zero and one",
        ),
        (
            np.array([[0.5, 0.6, 0.4]]),
            np.array([[0.5, -0.2, 0.8]]),
            "initial_reduced_states must be non-negative",
        ),
        (
            np.array([[0.5, 0.6, 0.4]]),
            np.array([[1.1, 0.2, 0.8]]),
            "susceptible component",
        ),
    ],
)
def test_sis_ensemble_rejects_invalid_state_values(
    susceptible_fraction: np.ndarray,
    initial_reduced_states: np.ndarray,
    match: str,
) -> None:
    """Ensemble state variables must satisfy their physical value bounds."""
    with pytest.raises(ValueError, match=match):
        SISEnsemble(
            times=np.array([0.0, 0.5, 1.0]),
            susceptible_fraction=susceptible_fraction,
            initial_reduced_states=initial_reduced_states,
        )


def test_event_trajectory_accepts_horizon_after_final_event() -> None:
    """The simulation horizon may follow the final recorded event."""
    trajectory = _event_trajectory()

    assert trajectory.simulation_end_time == 2.0
    np.testing.assert_array_equal(trajectory.susceptible + trajectory.infected, 100)


def test_event_trajectory_rejects_empty_times() -> None:
    """An event trajectory must contain its initial state."""
    with pytest.raises(ValueError, match="times cannot be empty"):
        SISEventTrajectory(
            times=np.array([], dtype=np.float64),
            susceptible=np.array([], dtype=np.int64),
            infected=np.array([], dtype=np.int64),
            simulation_end_time=1.0,
        )


@pytest.mark.parametrize(
    ("times", "match"),
    [
        (np.array([0.0, 0.0]), "strictly increasing"),
        (np.array([0.0, np.nan]), "finite values"),
    ],
)
def test_event_trajectory_rejects_invalid_times(
    times: np.ndarray,
    match: str,
) -> None:
    """Event times must be finite and strictly increasing."""
    with pytest.raises(ValueError, match=match):
        SISEventTrajectory(
            times=times,
            susceptible=np.array([3, 2], dtype=np.int64),
            infected=np.array([1, 2], dtype=np.int64),
            simulation_end_time=2.0,
        )


def test_event_trajectory_rejects_horizon_before_final_event() -> None:
    """The simulation horizon cannot truncate an already recorded event."""
    with pytest.raises(ValueError, match="cannot precede"):
        SISEventTrajectory(
            times=np.array([0.0, 1.0]),
            susceptible=np.array([3, 2], dtype=np.int64),
            infected=np.array([1, 2], dtype=np.int64),
            simulation_end_time=0.5,
        )


@pytest.mark.parametrize(
    ("susceptible", "infected", "match"),
    [
        (
            np.array([3.0, 2.0]),
            np.array([1, 2], dtype=np.int64),
            "integer counts",
        ),
        (
            np.array([3, -1], dtype=np.int64),
            np.array([1, 5], dtype=np.int64),
            "non-negative",
        ),
        (
            np.array([3, 3], dtype=np.int64),
            np.array([1, 2], dtype=np.int64),
            "conserve population size",
        ),
    ],
)
def test_event_trajectory_rejects_invalid_counts(
    susceptible: np.ndarray,
    infected: np.ndarray,
    match: str,
) -> None:
    """Event counts must be integral, non-negative and population-conserving."""
    with pytest.raises(ValueError, match=match):
        SISEventTrajectory(
            times=np.array([0.0, 1.0]),
            susceptible=susceptible,
            infected=infected,
            simulation_end_time=1.0,
        )


def test_sampled_trajectory_rejects_nonconserved_population() -> None:
    """Sampled susceptible and infected counts must conserve population size."""
    with pytest.raises(ValueError, match="conserve population size"):
        SISSampledTrajectory(
            times=np.array([0.0, 1.0]),
            susceptible=np.array([3, 3], dtype=np.int64),
            infected=np.array([1, 2], dtype=np.int64),
        )


def test_piecewise_constant_sampling_is_right_continuous() -> None:
    """An event at an evaluation time should supply the new value."""
    sampled = _sample_piecewise_constant(
        event_times=np.array([0.0, 0.4, 1.1]),
        event_values=np.array([90, 89, 90], dtype=np.int64),
        evaluation_times=np.array([0.0, 0.2, 0.4, 0.8, 1.5]),
    )

    np.testing.assert_array_equal(sampled, [90, 90, 89, 89, 90])


def test_piecewise_constant_sampling_rejects_time_before_initial_event() -> None:
    """The state is unknown before the initial event time."""
    with pytest.raises(ValueError, match="cannot precede"):
        _sample_piecewise_constant(
            event_times=np.array([1.0, 2.0]),
            event_values=np.array([3, 2], dtype=np.int64),
            evaluation_times=np.array([0.5, 1.5]),
        )


def test_sample_sis_trajectory_samples_both_counts_to_horizon() -> None:
    """SIS trajectory sampling should carry the final state to the horizon."""
    times = np.array([0.0, 0.2, 0.4, 0.8, 1.1, 2.0])

    sampled = sample_sis_trajectory(_event_trajectory(), times)

    assert isinstance(sampled, SISSampledTrajectory)
    np.testing.assert_array_equal(sampled.times, times)
    np.testing.assert_array_equal(sampled.susceptible, [90, 90, 89, 89, 90, 90])
    np.testing.assert_array_equal(sampled.infected, [10, 10, 11, 11, 10, 10])


def test_sample_sis_trajectory_rejects_time_past_horizon() -> None:
    """A trajectory cannot be evaluated beyond its simulated interval."""
    with pytest.raises(ValueError, match="cannot exceed"):
        sample_sis_trajectory(
            _event_trajectory(),
            times=np.array([0.0, 2.1]),
        )


def test_simulate_sis_is_reproducible_and_population_conserving() -> None:
    """The seed should reproduce an EoN event trajectory on a fixed graph."""
    graph = nx.path_graph(5)

    first = simulate_sis(
        graph,
        beta=0.8,
        gamma=1.0,
        initial_infecteds={0, 1},
        t_max=2.0,
        seed=7,
    )
    second = simulate_sis(
        graph,
        beta=0.8,
        gamma=1.0,
        initial_infecteds={0, 1},
        t_max=2.0,
        seed=7,
    )

    np.testing.assert_array_equal(first.times, second.times)
    np.testing.assert_array_equal(first.susceptible, second.susceptible)
    np.testing.assert_array_equal(first.infected, second.infected)
    np.testing.assert_array_equal(first.susceptible + first.infected, 5)
    assert first.times[0] == 0.0
    assert first.times[-1] <= first.simulation_end_time == 2.0


def test_simulate_sis_handles_empty_initial_infected_set() -> None:
    """The disease-free state should remain absorbing over the time horizon."""
    trajectory = simulate_sis(
        nx.path_graph(4),
        beta=0.8,
        gamma=1.0,
        initial_infecteds=set(),
        t_min=2.0,
        t_max=5.0,
        seed=3,
    )
    sampled = sample_sis_trajectory(
        trajectory,
        times=np.array([2.0, 3.0, 5.0]),
    )

    np.testing.assert_array_equal(trajectory.times, [2.0])
    np.testing.assert_array_equal(sampled.susceptible, [4, 4, 4])
    np.testing.assert_array_equal(sampled.infected, [0, 0, 0])


def test_simulate_sis_ensemble_returns_aligned_realisations() -> None:
    """The runner should align fractions and initial states on shared axes."""
    times = np.array([0.0, 0.5, 1.0])

    ensemble = simulate_sis_ensemble(
        graph=nx.path_graph(12),
        beta=0.8,
        gamma=1.0,
        initial_infected_probability=0.25,
        times=times,
        n_realisations=4,
        seed=17,
    )

    assert isinstance(ensemble, SISEnsemble)
    np.testing.assert_array_equal(ensemble.times, times)
    assert ensemble.susceptible_fraction.shape == (4, 3)
    assert ensemble.initial_reduced_states.shape == (4, 3)
    np.testing.assert_allclose(
        ensemble.susceptible_fraction[:, 0],
        ensemble.initial_reduced_states[:, 0],
    )


def test_simulate_sis_ensemble_is_reproducible() -> None:
    """One master seed should reproduce initial states and epidemic histories."""
    arguments = {
        "graph": nx.path_graph(12),
        "beta": 0.8,
        "gamma": 1.0,
        "initial_infected_probability": 0.25,
        "times": np.array([0.0, 0.5, 1.0]),
        "n_realisations": 4,
        "seed": 17,
    }

    first = simulate_sis_ensemble(**arguments)
    second = simulate_sis_ensemble(**arguments)

    np.testing.assert_array_equal(first.times, second.times)
    np.testing.assert_array_equal(
        first.susceptible_fraction,
        second.susceptible_fraction,
    )
    np.testing.assert_array_equal(
        first.initial_reduced_states,
        second.initial_reduced_states,
    )


def test_simulate_sis_ensemble_is_worker_count_independent() -> None:
    """Parallelism must not change seeded trajectories or their ordering."""
    arguments = {
        "graph": nx.barabasi_albert_graph(24, 2, seed=3),
        "beta": 0.8,
        "gamma": 1.0,
        "initial_infected_probability": 0.25,
        "times": np.array([0.0, 0.5, 1.0]),
        "n_realisations": 3,
        "seed": 17,
    }

    serial = simulate_sis_ensemble(**arguments, n_workers=1)
    parallel = simulate_sis_ensemble(**arguments, n_workers=2)
    repeated_with_excess_workers = simulate_sis_ensemble(**arguments, n_workers=8)

    for candidate in (parallel, repeated_with_excess_workers):
        np.testing.assert_array_equal(candidate.times, serial.times)
        np.testing.assert_array_equal(
            candidate.susceptible_fraction,
            serial.susceptible_fraction,
        )
        np.testing.assert_array_equal(
            candidate.initial_reduced_states,
            serial.initial_reduced_states,
        )


def test_simulate_sis_ensemble_uses_distinct_simulation_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each realisation should receive a new seed from the simulation stream."""
    received_seeds: list[int] = []

    def record_simulation_seed(
        graph: nx.Graph,
        beta: float,
        gamma: float,
        initial_infecteds: tuple[int, ...],
        *,
        t_max: float,
        seed: int,
    ) -> SISEventTrajectory:
        del beta, gamma
        received_seeds.append(seed)
        n_infected = len(initial_infecteds)
        n_nodes = graph.number_of_nodes()
        return SISEventTrajectory(
            times=np.array([0.0]),
            susceptible=np.array([n_nodes - n_infected], dtype=np.int64),
            infected=np.array([n_infected], dtype=np.int64),
            simulation_end_time=t_max,
        )

    monkeypatch.setattr(sis_module, "simulate_sis", record_simulation_seed)

    simulate_sis_ensemble(
        graph=nx.path_graph(8),
        beta=0.8,
        gamma=1.0,
        initial_infected_probability=0.25,
        times=np.array([0.0, 1.0]),
        n_realisations=4,
        seed=17,
    )

    assert len(received_seeds) == 4
    assert len(set(received_seeds)) == 4


@pytest.mark.parametrize(
    ("times", "match"),
    [
        (np.array([], dtype=np.float64), "cannot be empty"),
        (np.array([[0.0, 1.0]]), "one-dimensional"),
        (np.array([0.0, 0.0]), "strictly increasing"),
        (np.array([0.0, np.nan]), "finite values"),
        (np.array([-1.0, 0.0]), "final evaluation time must be positive"),
    ],
)
def test_simulate_sis_ensemble_rejects_invalid_times(
    times: np.ndarray,
    match: str,
) -> None:
    """The runner should reject invalid grids before starting simulations."""
    with pytest.raises(ValueError, match=match):
        simulate_sis_ensemble(
            graph=nx.path_graph(4),
            beta=0.8,
            gamma=1.0,
            initial_infected_probability=0.25,
            times=times,
            n_realisations=2,
            seed=17,
        )


@pytest.mark.parametrize("n_realisations", [0, -1, 1.5])
def test_simulate_sis_ensemble_rejects_invalid_realisation_count(
    n_realisations: int | float,
) -> None:
    """The requested ensemble size must be a strictly positive integer."""
    with pytest.raises(ValueError, match="positive integer"):
        simulate_sis_ensemble(
            graph=nx.path_graph(4),
            beta=0.8,
            gamma=1.0,
            initial_infected_probability=0.25,
            times=np.array([0.0, 1.0]),
            n_realisations=n_realisations,  # type: ignore[arg-type]
            seed=17,
        )


@pytest.mark.parametrize("n_workers", [0, -1, 1.5])
def test_simulate_sis_ensemble_rejects_invalid_worker_count(
    n_workers: int | float,
) -> None:
    """The number of workers must be a strictly positive integer."""
    with pytest.raises(ValueError, match="n_workers must be a positive integer"):
        simulate_sis_ensemble(
            graph=nx.path_graph(4),
            beta=0.8,
            gamma=1.0,
            initial_infected_probability=0.25,
            times=np.array([0.0, 1.0]),
            n_realisations=2,
            n_workers=n_workers,  # type: ignore[arg-type]
            seed=17,
        )


@pytest.mark.parametrize(
    ("beta", "gamma", "match"),
    [
        (-0.1, 1.0, "beta"),
        (np.nan, 1.0, "beta"),
        (0.5, -0.1, "gamma"),
        (0.5, np.inf, "gamma"),
    ],
)
def test_simulate_sis_rejects_invalid_rates(
    beta: float,
    gamma: float,
    match: str,
) -> None:
    """Infection and recovery rates must be finite and non-negative."""
    with pytest.raises(ValueError, match=match):
        simulate_sis(
            nx.path_graph(3),
            beta=beta,
            gamma=gamma,
            initial_infecteds={0},
            t_max=1.0,
        )


def test_simulate_sis_rejects_unknown_initial_infected_node() -> None:
    """Every initially infected node must belong to the simulated graph."""
    with pytest.raises(ValueError, match="valid node labels"):
        simulate_sis(
            nx.path_graph(3),
            beta=0.5,
            gamma=1.0,
            initial_infecteds={10},
            t_max=1.0,
        )


@pytest.mark.parametrize(
    ("t_min", "t_max"),
    [(1.0, 1.0), (2.0, 1.0), (np.nan, 1.0), (0.0, np.inf)],
)
def test_simulate_sis_rejects_invalid_time_interval(
    t_min: float,
    t_max: float,
) -> None:
    """The simulation interval must be finite and have positive duration."""
    with pytest.raises(ValueError, match="t_max greater than t_min"):
        simulate_sis(
            nx.path_graph(3),
            beta=0.5,
            gamma=1.0,
            initial_infecteds={0},
            t_min=t_min,
            t_max=t_max,
        )
