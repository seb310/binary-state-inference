"""Module containing functions used to simulate the SIS model on networks."""

from collections.abc import Collection, Hashable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import EoN
import networkx as nx
import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm

from bsinference.simulation.initial_conditions import sample_bernoulli_state_1_nodes
from bsinference.simulation.observables import reduced_binary_state


@dataclass(frozen=True)
class SISEventTrajectory:
    """
    Event-time trajectory of a continuous-time SIS simulation.

    Attributes
    ----------
    times : NDArray[np.float64]
        Strictly increasing event times, with shape ``(n_events,)``.
    susceptible : NDArray[np.int64]
        Number of susceptible nodes at each event time, with shape
        ``(n_events,)``.
    infected : NDArray[np.int64]
        Number of infected nodes at each event time, with shape
        ``(n_events,)``.
    simulation_end_time : float
        Requested simulation end time, or simulation horizon. This is greater
        than or equal to the final recorded event time and defines the latest
        time at which the trajectory may be sampled.

    Notes
    -----
    The trajectory is recorded at the initial time and whenever an infection or
    recovery event changes the node counts. Its final time can therefore precede
    the requested simulation end time if no further events occur before the end
    of the simulated interval.
    """

    times: NDArray[np.float64]
    susceptible: NDArray[np.int64]
    infected: NDArray[np.int64]
    simulation_end_time: float

    def __post_init__(self) -> None:
        """Validate the event-time trajectory arrays and population counts."""
        if self.times.ndim != 1:
            raise ValueError("times must be one-dimensional.")
        if self.susceptible.ndim != 1:
            raise ValueError("susceptible must be one-dimensional.")
        if self.infected.ndim != 1:
            raise ValueError("infected must be one-dimensional.")

        if len(self.times) == 0:
            raise ValueError("times cannot be empty.")
        if self.susceptible.shape != self.times.shape:
            raise ValueError("susceptible must have the same shape as times.")
        if self.infected.shape != self.times.shape:
            raise ValueError("infected must have the same shape as times.")

        if not np.all(np.isfinite(self.times)):
            raise ValueError("times must contain only finite values.")
        if np.any(np.diff(self.times) <= 0.0):
            raise ValueError("times must be strictly increasing.")

        if not np.isfinite(self.simulation_end_time):
            raise ValueError("simulation_end_time must be finite.")
        if self.simulation_end_time < self.times[-1]:
            raise ValueError("simulation_end_time cannot precede the final event time.")

        if not np.issubdtype(self.susceptible.dtype, np.integer):
            raise ValueError("susceptible must contain integer counts.")
        if not np.issubdtype(self.infected.dtype, np.integer):
            raise ValueError("infected must contain integer counts.")
        if np.any(self.susceptible < 0):
            raise ValueError("susceptible counts must be non-negative.")
        if np.any(self.infected < 0):
            raise ValueError("infected counts must be non-negative.")

        population_sizes = self.susceptible + self.infected
        if population_sizes[0] <= 0:
            raise ValueError("the simulated population must contain at least one node.")
        if np.any(population_sizes != population_sizes[0]):
            raise ValueError(
                "susceptible and infected counts must conserve population size."
            )


@dataclass(frozen=True)
class SISSampledTrajectory:
    """
    Sampled trajectory of a continuous-time SIS simulation.

    Attributes
    ----------
    times : NDArray[np.float64]
        Strictly increasing evaluation times, with shape ``(n_times,)``.
    susceptible : NDArray[np.int64]
        Number of susceptible nodes at each evaluation time, with shape
        ``(n_times,)``.
    infected : NDArray[np.int64]
        Number of infected nodes at each evaluation time, with shape
        ``(n_times,)``.
    """

    times: NDArray[np.float64]
    susceptible: NDArray[np.int64]
    infected: NDArray[np.int64]

    def __post_init__(self) -> None:
        """Validate the sampled trajectory arrays and population counts."""
        if self.times.ndim != 1:
            raise ValueError("times must be one-dimensional.")
        if self.susceptible.ndim != 1:
            raise ValueError("susceptible must be one-dimensional.")
        if self.infected.ndim != 1:
            raise ValueError("infected must be one-dimensional.")

        if len(self.times) == 0:
            raise ValueError("times cannot be empty.")
        if self.susceptible.shape != self.times.shape:
            raise ValueError("susceptible must have the same shape as times.")
        if self.infected.shape != self.times.shape:
            raise ValueError("infected must have the same shape as times.")

        if not np.all(np.isfinite(self.times)):
            raise ValueError("times must contain only finite values.")
        if np.any(np.diff(self.times) <= 0.0):
            raise ValueError("times must be strictly increasing.")

        if not np.issubdtype(self.susceptible.dtype, np.integer):
            raise ValueError("susceptible must contain integer counts.")
        if not np.issubdtype(self.infected.dtype, np.integer):
            raise ValueError("infected must contain integer counts.")
        if np.any(self.susceptible < 0):
            raise ValueError("susceptible counts must be non-negative.")
        if np.any(self.infected < 0):
            raise ValueError("infected counts must be non-negative.")

        population_sizes = self.susceptible + self.infected
        if population_sizes[0] <= 0:
            raise ValueError("the simulated population must contain at least one node.")
        if np.any(population_sizes != population_sizes[0]):
            raise ValueError(
                "susceptible and infected counts must conserve population size."
            )


@dataclass(frozen=True)
class SISEnsemble:
    """
    Ensemble trajectories of continuous-time SIS simulations.

    Attributes
    ----------
    times : NDArray[np.float64]
        Strictly increasing evaluation times shared by all simulations in the
        ensemble. Has shape ``(n_times,)``.
    susceptible_fraction : NDArray[np.float64]
        Fraction of susceptible nodes for each trajectory in the ensemble. Has
        shape ``(n_realisations, n_times)``.
    initial_reduced_states : NDArray[np.float64]
        Initial state variable (phi_S(t=0), phi_{SI}(t=0), phi_{SS}(t=0)) for
        each trajectory in the ensemble. Has shape ``(n_realisations, 3)``.
    """

    times: NDArray[np.float64]
    susceptible_fraction: NDArray[np.float64]
    initial_reduced_states: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate the ensemble dimensions and state values."""
        if self.times.ndim != 1:
            raise ValueError("times must be one-dimensional.")
        if len(self.times) == 0:
            raise ValueError("times cannot be empty.")
        if not np.all(np.isfinite(self.times)):
            raise ValueError("times must contain only finite values.")
        if np.any(np.diff(self.times) <= 0.0):
            raise ValueError("times must be strictly increasing.")

        if self.susceptible_fraction.ndim != 2:
            raise ValueError("susceptible_fraction must be two-dimensional.")
        if self.initial_reduced_states.ndim != 2:
            raise ValueError("initial_reduced_states must be two-dimensional.")

        n_realisations = self.susceptible_fraction.shape[0]
        if n_realisations == 0:
            raise ValueError("the ensemble must contain at least one realisation.")
        if self.susceptible_fraction.shape[1] != len(self.times):
            raise ValueError(
                "susceptible_fraction must have one column per evaluation time."
            )
        if self.initial_reduced_states.shape != (n_realisations, 3):
            raise ValueError(
                f"initial_reduced_states must have shape ({n_realisations}, 3)."
            )

        if not np.all(np.isfinite(self.susceptible_fraction)):
            raise ValueError("susceptible_fraction must contain only finite values.")
        if np.any(
            (self.susceptible_fraction < 0.0) | (self.susceptible_fraction > 1.0)
        ):
            raise ValueError("susceptible_fraction must lie between zero and one.")

        if not np.all(np.isfinite(self.initial_reduced_states)):
            raise ValueError("initial_reduced_states must contain only finite values.")
        if np.any(self.initial_reduced_states < 0.0):
            raise ValueError("initial_reduced_states must be non-negative.")
        if np.any(self.initial_reduced_states[:, 0] > 1.0):
            raise ValueError(
                "the susceptible component of initial_reduced_states must not "
                "exceed one."
            )


def _sample_piecewise_constant(
    event_times: NDArray[np.float64],
    event_values: NDArray[np.int64],
    evaluation_times: NDArray[np.float64],
) -> NDArray[np.int64]:
    """
    Sample event values as a right-continuous piecewise-constant trajectory.

    At each evaluation time, return the value associated with the most recent
    event time. An event occurring exactly at an evaluation time is included.

    Parameters
    ----------
    event_times : NDArray[np.float64]
        Strictly increasing event times, with shape ``(n_events,)``.
    event_values : NDArray[np.int64]
        Values following each event, with shape ``(n_events,)``.
    evaluation_times : NDArray[np.float64]
        Strictly increasing times at which to sample the trajectory, with shape
        ``(n_times,)``.

    Returns
    -------
    NDArray[np.int64]
        Sampled values, with shape ``(n_times,)``.
    """
    if event_times.ndim != 1:
        raise ValueError("event_times must be one-dimensional.")
    if event_values.ndim != 1:
        raise ValueError("event_values must be one-dimensional.")
    if evaluation_times.ndim != 1:
        raise ValueError("evaluation_times must be one-dimensional.")

    if len(event_times) == 0:
        raise ValueError("event_times cannot be empty.")
    if len(evaluation_times) == 0:
        raise ValueError("evaluation_times cannot be empty.")
    if event_values.shape != event_times.shape:
        raise ValueError("event_values must have the same shape as event_times.")

    if not np.all(np.isfinite(event_times)):
        raise ValueError("event_times must contain only finite values.")
    if not np.all(np.isfinite(evaluation_times)):
        raise ValueError("evaluation_times must contain only finite values.")

    if np.any(np.diff(event_times) <= 0.0):
        raise ValueError("event_times must be strictly increasing.")
    if np.any(np.diff(evaluation_times) <= 0.0):
        raise ValueError("evaluation_times must be strictly increasing.")

    if evaluation_times[0] < event_times[0]:
        raise ValueError("evaluation_times cannot precede the initial event time.")

    indices = (
        np.searchsorted(
            event_times,
            evaluation_times,
            side="right",
        )
        - 1
    )

    return event_values[indices]


def simulate_sis(
    graph: nx.Graph,
    beta: float,
    gamma: float,
    initial_infecteds: Collection[Hashable],
    *,
    t_min: float = 0.0,
    t_max: float,
    seed: int | None = None,
) -> SISEventTrajectory:
    """
    Simulate the continuous-time Markovian SIS model on a given graph.

    Parameters
    ----------
    graph : nx.Graph
        The input graph on which to simulate the SIS model.
    beta : float
        The per-edge infection rate.
    gamma : float
        The recovery rate.
    initial_infecteds : Collection[Hashable]
        A collection of node labels that are initially infected.
    t_min : float
        The simulation starting time. Default is 0.0.
    t_max : float
        The maximum simulation time.
    seed : int | None, optional
        The random seed for reproducibility. If None, a random seed is used.

    Returns
    -------
    SISEventTrajectory
        The event times and corresponding susceptible and infected node counts.
    """
    # Validate that the graph is not empty
    if graph.number_of_nodes() == 0:
        raise ValueError("The input graph must contain at least one node.")

    # Validate that initial_infecteds are valid node labels
    if not all(node in graph for node in initial_infecteds):
        raise ValueError(
            "All initial infecteds must be valid node labels in the graph."
        )

    # Validate that beta and gamma are non-negative
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("Infection rate (beta) must be non-negative.")
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("Recovery rate (gamma) must be non-negative.")

    # Validate ordered time interval
    if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max <= t_min:
        raise ValueError(
            "t_min and t_max must be finite, with t_max greater than t_min."
        )

    # Construct the rng
    rng = np.random.default_rng(seed=seed)

    # Run SIS simulation
    times, susceptible, infected = EoN.fast_SIS(
        G=graph,
        tau=beta,
        gamma=gamma,
        initial_infecteds=initial_infecteds,
        tmin=t_min,
        tmax=t_max,
        rng=rng,
    )

    return SISEventTrajectory(
        times=np.array(times, dtype=np.float64),
        susceptible=np.array(susceptible, dtype=np.int64),
        infected=np.array(infected, dtype=np.int64),
        simulation_end_time=t_max,
    )


def sample_sis_trajectory(
    trajectory: SISEventTrajectory,
    times: NDArray[np.float64],
) -> SISSampledTrajectory:
    """
    Sample a continuous-time SIS trajectory at specified evaluation times.

    Parameters
    ----------
    trajectory : SISEventTrajectory
        The event-time trajectory of the SIS simulation.
    times : NDArray[np.float64]
        Strictly increasing evaluation times at which to sample the trajectory.

    Returns
    -------
    SISSampledTrajectory
        The sampled trajectory at the specified evaluation times.
    """
    # Validate that the evaluation times are one-dimensional
    if times.ndim != 1:
        raise ValueError("times must be one-dimensional.")

    # Validate that the evaluation times are non empty
    if len(times) == 0:
        raise ValueError("times cannot be empty.")

    # Validate that the final evaluation time does not exceed the simulation end time
    if times[-1] > trajectory.simulation_end_time:
        raise ValueError("times cannot exceed the trajectory simulation end time.")

    susceptible = _sample_piecewise_constant(
        event_times=trajectory.times,
        event_values=trajectory.susceptible,
        evaluation_times=times,
    )
    infected = _sample_piecewise_constant(
        event_times=trajectory.times,
        event_values=trajectory.infected,
        evaluation_times=times,
    )

    return SISSampledTrajectory(
        times=times,
        susceptible=susceptible,
        infected=infected,
    )


@dataclass(frozen=True)
class _SISRealisationTask:
    """
    Task parameters for one SIS ensemble worker.

    Attributes
    ----------
    index : int
        The index of the realisation in the ensemble.
    initial_infecteds : tuple[Hashable, ...]
        The initial infected nodes for the realisation.
    simulation_seed : int
        The random seed for the SIS simulation of the realisation.
    """

    index: int
    initial_infecteds: tuple[Hashable, ...]
    simulation_seed: int


@dataclass(frozen=True)
class _SISRealisationResult:
    """
    Results returned by one SIS ensemble worker.

    Attributes
    ----------
    index : int
        The index of the realisation in the ensemble.
    susceptible_fraction : NDArray[np.float64]
        The fraction of susceptible nodes at the sampled times.
    initial_reduced_state : NDArray[np.float64]
        The initial reduced state of the graph.
    """

    index: int
    susceptible_fraction: NDArray[np.float64]
    initial_reduced_state: NDArray[np.float64]


def _simulate_sis_realisation(
    task: _SISRealisationTask,
    *,
    graph: nx.Graph,
    beta: float,
    gamma: float,
    times: NDArray[np.float64],
) -> _SISRealisationResult:
    """
    Helper function to simulate one SIS realisation for the ensemble.

    Parameters
    ----------
    task : _SISRealisationTask
        The task parameters for the realisation.
    graph : nx.Graph
        The input graph on which to simulate the SIS model.
    beta : float
        The per-edge infection rate.
    gamma : float
        The recovery rate.
    times : NDArray[np.float64]
        Strictly increasing evaluation times at which to sample the trajectory.

    Returns
    -------
    _SISRealisationResult
        The results of the SIS realisation, including the index, susceptible
        fraction, and initial reduced state.
    """
    # Extract realisation task parameters
    initial_infecteds = task.initial_infecteds
    simulation_seed = task.simulation_seed

    # Compute initial reduced state
    initial_reduced_state = reduced_binary_state(
        graph=graph,
        state_1_nodes=initial_infecteds,
    )

    # Simulate the SIS process
    sis_event_trajectory = simulate_sis(
        graph=graph,
        beta=beta,
        gamma=gamma,
        initial_infecteds=initial_infecteds,
        t_max=times[-1],
        seed=simulation_seed,
    )

    # Sample the trajectory on ``times``
    sis_sampled_trajectory = sample_sis_trajectory(
        trajectory=sis_event_trajectory,
        times=times,
    )

    # Convert counts to fractions
    susceptible_fraction = sis_sampled_trajectory.susceptible / graph.number_of_nodes()

    return _SISRealisationResult(
        index=task.index,
        susceptible_fraction=susceptible_fraction,
        initial_reduced_state=initial_reduced_state,
    )


def simulate_sis_ensemble(
    graph: nx.Graph,
    beta: float,
    gamma: float,
    initial_infected_probability: float,
    times: NDArray[np.float64],
    *,
    n_realisations: int,
    seed: int | None = None,
    n_workers: int = 1,
    show_progress: bool = False,
) -> SISEnsemble:
    """
    Simulate an ensemble of continuous-time SIS trajectories on a given graph.

    Parameters
    ----------
    graph : nx.Graph
        The input graph on which to simulate the SIS model.
    beta : float
        The per-edge infection rate.
    gamma : float
        The recovery rate.
    initial_infected_probability : float
        The probability of each node being initially infected.
    times : NDArray[np.float64]
        Strictly increasing evaluation times at which to sample the trajectories.
    n_realisations : int
        The number of independent SIS simulations to run.
    seed : int | None, optional
        The random seed for reproducibility. If None, a random seed is used.
    n_workers : int, optional
        The number of parallel workers to use for the ensemble simulations.
        Default is 1 (no parallelism).
    show_progress : bool, optional
        Whether to display a progress bar for the ensemble simulations. Default is False.

    Returns
    -------
    SISEnsemble
        The ensemble of sampled trajectories and initial reduced states.

    Raises
    ------
    ValueError
        If any of the input parameters are invalid, such as an empty graph,
        non-positive number of realisations or workers, or invalid evaluation
        times.
    """
    # Validate times is one-dimensional
    if times.ndim != 1:
        raise ValueError("times must be one-dimensional.")
    # Validate times is not empty
    if len(times) == 0:
        raise ValueError("times cannot be empty.")
    # Validate times is strictly increasing
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be strictly increasing.")
    # Validate times is finite
    if not np.all(np.isfinite(times)):
        raise ValueError("times must contain only finite values.")
    # Validate times is compatible with the simulation time interval
    if times[-1] <= 0.0:
        raise ValueError("the final evaluation time must be positive.")
    if times[0] < 0.0:
        raise ValueError("times cannot precede the simulation starting time.")
    # Validate n_realisations is a positive integer
    if not isinstance(n_realisations, (int, np.integer)) or n_realisations <= 0:
        raise ValueError("n_realisations must be a positive integer.")
    # Validate n_workers is a positive integer
    if not isinstance(n_workers, (int, np.integer)) or n_workers <= 0:
        raise ValueError("n_workers must be a positive integer.")

    # Define arrays to store results
    susceptible_fraction = np.empty(
        (n_realisations, len(times)),
        dtype=np.float64,
    )
    initial_reduced_states = np.empty(
        (n_realisations, 3),
        dtype=np.float64,
    )

    # Initialise rngs
    initial_seed, simulation_seed = np.random.SeedSequence(seed).spawn(2)

    initial_rng = np.random.default_rng(initial_seed)
    simulation_seed_rng = np.random.default_rng(simulation_seed)

    # Define task list
    tasks = []

    for index in range(n_realisations):
        # Sample initial fraction of infected nodes
        sampled_initial_infecteds = sample_bernoulli_state_1_nodes(
            graph=graph, probability=initial_infected_probability, rng=initial_rng
        )

        # Store initially infected nodes in graph-node order
        initial_infecteds = tuple(
            node for node in graph.nodes if node in sampled_initial_infecteds
        )

        # Initialise the simulation seed
        simulation_seed = int(simulation_seed_rng.integers(0, np.iinfo(np.uint32).max))

        # Append to tasks
        tasks.append(
            _SISRealisationTask(
                index=index,
                initial_infecteds=initial_infecteds,
                simulation_seed=simulation_seed,
            )
        )

    # Initialise worker
    worker = partial(
        _simulate_sis_realisation,
        graph=graph,
        beta=beta,
        gamma=gamma,
        times=times,
    )

    # Run simulations sequentially
    if n_workers == 1:
        results = map(worker, tasks)

        for result in tqdm(
            results,
            total=n_realisations,
            disable=not show_progress,
            desc="SIS realisations",
        ):
            susceptible_fraction[result.index] = result.susceptible_fraction
            initial_reduced_states[result.index] = result.initial_reduced_state

    # Run simulations in parallel
    else:
        effective_workers = min(int(n_workers), int(n_realisations))

        with ProcessPoolExecutor(max_workers=effective_workers) as executor:
            results = executor.map(worker, tasks)

            for result in tqdm(
                results,
                total=n_realisations,
                disable=not show_progress,
                desc="SIS realisations",
            ):
                susceptible_fraction[result.index] = result.susceptible_fraction
                initial_reduced_states[result.index] = result.initial_reduced_state

    return SISEnsemble(
        times=times,
        susceptible_fraction=susceptible_fraction,
        initial_reduced_states=initial_reduced_states,
    )
