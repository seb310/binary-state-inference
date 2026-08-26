"""Tests for the neighbourhood-resolved approximate master equations (AMEs).

The tests in this module exercise the complete right-hand side assembled by
``ame_rhs``.  In particular, they check all three mechanisms appearing in the
AME equations:

1. transitions of the focal node between states 0 and 1;
2. movement from class ``(k, m)`` to ``(k, m + 1)`` when a state-0 neighbour
   makes a forward transition; and
3. movement from class ``(k, m)`` to ``(k, m - 1)`` when a state-1 neighbour
   makes a reverse transition.

The state passed to ``ame_rhs`` is ordered as ``[state_0, state_1]``, where
each block follows the ordering defined by ``AMEStateLayout.states``.
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from bsinference.ame.degree_distributions import (
    DegreeDistribution,
    k_regular_degree_distribution,
)
from bsinference.ame.equations import ame_rhs
from bsinference.ame.initial_conditions import (
    independent_bernoulli_initial_conditions,
)
from bsinference.ame.models import NodeTransitionRates, SISDynamics
from bsinference.ame.state import AMEStateLayout


class WrongShapeDynamics:
    """Return finite, non-negative rates with a broadcastable but wrong shape.

    A one-element array can silently broadcast across every ``(k, m)`` class
    during NumPy arithmetic.  This deliberately malformed dynamics class lets
    us verify that ``ame_rhs`` rejects such output before using it in either the
    closure calculation or the AME equations.
    """

    def transition_rates(
        self,
        t: float,
        layout: AMEStateLayout,
        state_0: NDArray[np.float64],
        state_1: NDArray[np.float64],
    ) -> NodeTransitionRates:
        """Return rate arrays of shape ``(1,)`` regardless of the layout."""
        del t, layout, state_0, state_1
        return NodeTransitionRates(
            forward=np.array([0.5], dtype=np.float64),
            reverse=np.array([0.2], dtype=np.float64),
        )


def test_ame_rhs_matches_hand_calculation_for_degree_two_sis() -> None:
    """Compare the complete SIS AME derivative with a hand calculation.

    A 2-regular layout contains the classes ``(2, 0)``, ``(2, 1)``, and
    ``(2, 2)``.  The two conditional state blocks used here are

    ``state_0 = [0.2, 0.3, 0.1]`` and
    ``state_1 = [0.1, 0.2, 0.1]``.

    Together they sum to one, as required for the conditional probabilities
    associated with degree two.  With ``beta = 0.5`` and ``gamma = 0.2``, the
    node-transition rates are ``F = [0, 0.5, 1]`` and
    ``R = [0.2, 0.2, 0.2]``.  Direct substitution into Eqs. 12 and 13 gives the
    expected derivative below.  Because this calculation includes both
    boundary classes, it also checks that the ``m - 1`` and ``m + 1`` inflows
    use the correct source indices without wrapping around the arrays.
    """
    distribution = k_regular_degree_distribution(regular_degree=2)
    layout = AMEStateLayout(distribution)

    state_0 = np.array([0.2, 0.3, 0.1], dtype=np.float64)
    state_1 = np.array([0.1, 0.2, 0.1], dtype=np.float64)
    state = np.concatenate([state_0, state_1])

    dynamics = SISDynamics(beta=0.5, gamma=0.2)

    # The first three entries are d(state_0)/dt and the final three entries
    # are d(state_1)/dt, in the layout order m = 0, 1, 2.
    expected_derivative = np.array(
        [
            -1.0 / 175.0,
            -19.0 / 175.0,
            -39.0 / 700.0,
            -3.0 / 25.0,
            11.0 / 100.0,
            9.0 / 50.0,
        ],
        dtype=np.float64,
    )

    derivative = ame_rhs(
        t=0.0,
        state=state,
        layout=layout,
        dynamics=dynamics,
    )

    np.testing.assert_allclose(derivative, expected_derivative)
    assert derivative.shape == state.shape
    assert derivative.dtype == np.float64


def test_ame_rhs_conserves_probability_for_each_degree() -> None:
    """Check conditional-probability conservation separately for every degree.

    The AME redistributes probability among node states and neighbourhood
    classes, but it cannot create or destroy degree-k nodes.  Consequently,
    for every represented degree ``k``, the following identity must hold:

    ``sum_m [d state_0(k,m)/dt + d state_1(k,m)/dt] = 0``.

    A heterogeneous, non-contiguous support is used so this test also confirms
    that transitions never leak between the final class of one degree and the
    first class of another degree.
    """
    distribution = DegreeDistribution(
        degrees=np.array([1, 3]),
        probabilities=np.array([0.25, 0.75]),
    )
    layout = AMEStateLayout(distribution)
    state_0, state_1 = independent_bernoulli_initial_conditions(
        layout=layout,
        p0=0.3,
    )
    state = np.concatenate([state_0, state_1])

    derivative = ame_rhs(
        t=1.25,
        state=state,
        layout=layout,
        dynamics=SISDynamics(beta=0.4, gamma=0.7),
    )

    n = layout.n_states
    dstate_0_dt = derivative[:n]
    dstate_1_dt = derivative[n:]

    for degree in distribution.degrees:
        degree_mask = layout.degrees == degree
        degree_probability_derivative = np.sum(
            dstate_0_dt[degree_mask] + dstate_1_dt[degree_mask]
        )
        np.testing.assert_allclose(
            degree_probability_derivative,
            0.0,
            atol=1e-14,
        )


def test_ame_rhs_is_zero_when_all_transition_rates_are_zero() -> None:
    """Check that a system with no allowed transitions has zero derivative.

    Setting both SIS parameters to zero removes focal-node transitions and also
    makes every effective neighbour-transition rate zero.  No probability can
    therefore move either between node states or between neighbourhood classes.
    """
    distribution = k_regular_degree_distribution(regular_degree=3)
    layout = AMEStateLayout(distribution)
    state_0, state_1 = independent_bernoulli_initial_conditions(
        layout=layout,
        p0=0.4,
    )
    state = np.concatenate([state_0, state_1])

    derivative = ame_rhs(
        t=0.0,
        state=state,
        layout=layout,
        dynamics=SISDynamics(beta=0.0, gamma=0.0),
    )

    np.testing.assert_allclose(derivative, np.zeros_like(state))


def test_ame_rhs_handles_degree_zero_boundary() -> None:
    """Check a degree-zero node, for which no neighbour classes exist.

    The degree-zero layout contains only ``(0, 0)``.  Both neighbour-inflow
    masks are false, and the SIS infection rate is zero because ``m = 0``.
    Recovery is therefore the only active transition.  Starting from
    ``state_0 = 0.7`` and ``state_1 = 0.3`` with ``gamma = 0.2`` gives a
    recovery flux of ``0.2 * 0.3 = 0.06`` from state 1 to state 0.
    """
    distribution = DegreeDistribution(
        degrees=np.array([0]),
        probabilities=np.array([1.0]),
    )
    layout = AMEStateLayout(distribution)
    state = np.array([0.7, 0.3], dtype=np.float64)

    derivative = ame_rhs(
        t=0.0,
        state=state,
        layout=layout,
        dynamics=SISDynamics(beta=0.5, gamma=0.2),
    )

    expected_derivative = np.array([0.06, -0.06], dtype=np.float64)
    np.testing.assert_allclose(derivative, expected_derivative)


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (
            np.zeros((2, 3), dtype=np.float64),
            "state must be one-dimensional",
        ),
        (
            np.zeros(5, dtype=np.float64),
            "state must have shape",
        ),
        (
            np.array([0.2, 0.3, np.nan, 0.1, 0.2, 0.2]),
            "state must contain only finite values",
        ),
        (
            np.array([0.2, 0.3, 0.1, 0.1, np.inf, 0.2]),
            "state must contain only finite values",
        ),
    ],
    ids=["two-dimensional", "wrong-length", "nan", "infinity"],
)
def test_ame_rhs_rejects_invalid_state_arrays(
    state: NDArray[np.float64],
    message: str,
) -> None:
    """Check that malformed states fail before any AME arithmetic is attempted."""
    distribution = k_regular_degree_distribution(regular_degree=2)
    layout = AMEStateLayout(distribution)

    with pytest.raises(ValueError, match=message):
        ame_rhs(
            t=0.0,
            state=state,
            layout=layout,
            dynamics=SISDynamics(beta=0.5, gamma=0.2),
        )


def test_ame_rhs_rejects_broadcastable_transition_rate_arrays() -> None:
    """Check that model rates must have one entry for every ``(k, m)`` class.

    For a 2-regular layout, valid arrays have shape ``(3,)``.  The malformed
    model used here returns shape ``(1,)`` arrays.  NumPy could broadcast those
    arrays across the state, so an explicit error is essential to avoid a
    numerically plausible but scientifically incorrect derivative.
    """
    distribution = k_regular_degree_distribution(regular_degree=2)
    layout = AMEStateLayout(distribution)
    state_0 = np.array([0.2, 0.3, 0.1], dtype=np.float64)
    state_1 = np.array([0.1, 0.2, 0.1], dtype=np.float64)
    state = np.concatenate([state_0, state_1])

    with pytest.raises(
        ValueError,
        match="forward transition rates must have shape",
    ):
        ame_rhs(
            t=0.0,
            state=state,
            layout=layout,
            dynamics=WrongShapeDynamics(),
        )
