"""Reduced LNA coefficient models for binary-state dynamics."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.models import SISDynamics
from bsinference.ame.observables import ReducedAMETrajectory
from bsinference.ame.solver import AMETrajectory
from bsinference.ame.state import AMEStateLayout
from bsinference.lna.degree_factors import compute_sis_degree_factors
from bsinference.lna.diffusion import sis_reduced_diffusion
from bsinference.lna.jacobian import sis_reduced_jacobian


class ReducedBinaryLNAModel(Protocol):
    """Protocol for reduced binary-state LNA coefficient models."""

    def compute_coefficients(
        self,
        trajectory: AMETrajectory,
        layout: AMEStateLayout,
        reduced_trajectory: ReducedAMETrajectory,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute time-aligned Jacobian and diffusion matrices.

        Parameters
        ----------
        trajectory : AMETrajectory
            Full neighbourhood-resolved AME state trajectory. Needed to
            compute model-specific auxiliary quantities.
        layout : AMEStateLayout
            Full neighbourhood-resolved AME state layout. Provides the
            degree weights, degree support, and mean degree.
        reduced_trajectory : ReducedAMETrajectory
            Reduced state trajectory. Provides the (S, SI, SS) state at every
            time.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64]]
            Jacobian and diffusion arrays, each with shape
            ``(n_times, 3, 3)``.
        """
        ...


@dataclass(frozen=True)
class SISReducedLNA:
    """
    Reduced LNA coefficient model for SIS dynamics.

    Attributes
    ----------
    dynamics : SISDynamics
        SIS dynamics model, providing the infection and recovery rates.

    Methods
    -------
    compute_coefficients(trajectory, layout, reduced_trajectory)
        Compute time-aligned Jacobian and diffusion matrices along an AME trajectory.
    """

    dynamics: SISDynamics

    def compute_coefficients(
        self,
        trajectory: AMETrajectory,
        layout: AMEStateLayout,
        reduced_trajectory: ReducedAMETrajectory,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute SIS Jacobian and diffusion matrices along an AME trajectory."""

        reduced_state = reduced_trajectory.state

        # Validate that the trajectory and reduced trajectory have the same time points.
        if not np.array_equal(trajectory.times, reduced_trajectory.times):
            raise ValueError(
                "trajectory and reduced_trajectory must have identical times."
            )

        # Validate that the reduced trajectory has the expected shape (n_times, 3).
        expected_shape = (len(trajectory.times), 3)
        if reduced_state.shape != expected_shape:
            raise ValueError(
                f"reduced trajectory state must have shape {expected_shape}."
            )

        factors = compute_sis_degree_factors(trajectory=trajectory, layout=layout)

        mean_degree = layout.distribution.mean_degree

        n_times = len(trajectory.times)

        jacobian = np.empty((n_times, 3, 3), dtype=np.float64)
        diffusion = np.empty((n_times, 3, 3), dtype=np.float64)

        for index, state in enumerate(reduced_state):
            jacobian[index] = sis_reduced_jacobian(
                state=state,
                dynamics=self.dynamics,
                kappa_s2=factors.kappa_s2[index],
            )
            diffusion[index] = sis_reduced_diffusion(
                state=state,
                dynamics=self.dynamics,
                mean_degree=mean_degree,
                kappa_s2=factors.kappa_s2[index],
                kappa_s3=factors.kappa_s3[index],
                kappa_i2=factors.kappa_i2[index],
            )

        return jacobian, diffusion
