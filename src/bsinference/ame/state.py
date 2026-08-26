"""State layout for the neighborhood-resolved AME."""

import numpy as np

from bsinference.ame.degree_distributions import DegreeDistribution


class AMEStateLayout:
    """Describe the array layout of neighborhood-resolved AME states."""

    def __init__(self, distribution: DegreeDistribution) -> None:
        self.distribution = distribution

        states = [(int(k), m) for k in distribution.degrees for m in range(int(k) + 1)]

        self.states = np.asarray(states, dtype=int)
        self.degrees = self.states[:, 0]
        self.infected_neighbours = self.states[:, 1]
        self.susceptible_neighbours = self.degrees - self.infected_neighbours

        # Weight each (k, m) state by P(k), allowing sums such as
        # sum_{k,m} P(k) * f(k, m) to be evaluated as
        # np.sum(self.degree_weights * f).
        self.degree_weights = np.repeat(
            distribution.probabilities,
            distribution.degrees + 1,
        )

        self.lower_m_index = np.full(
            self.n_states,
            -1,
            dtype=int,
        )
        self.higher_m_index = np.full(
            self.n_states,
            -1,
            dtype=int,
        )

        index_by_state = {
            (int(k), int(m)): index for index, (k, m) in enumerate(self.states)
        }

        for index, (k, m) in enumerate(self.states):
            if m > 0:
                self.lower_m_index[index] = index_by_state[(int(k), int(m - 1))]

            if m < k:
                self.higher_m_index[index] = index_by_state[(int(k), int(m + 1))]

        self.has_lower_m = self.lower_m_index >= 0
        self.has_higher_m = self.higher_m_index >= 0

    @property
    def n_states(self) -> int:
        """Return the number of neighborhood states for one node state."""
        return len(self.states)
