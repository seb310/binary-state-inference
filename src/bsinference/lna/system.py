"""Time-aligned reduced mean and LNA coefficient trajectories."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bsinference.ame.observables import reduce_ame_trajectory
from bsinference.ame.solver import AMETrajectory
from bsinference.ame.state import AMEStateLayout
from bsinference.lna.models import ReducedBinaryLNAModel


@dataclass(frozen=True)
class LNASystemTrajectory:
    """
    Time-aligned reduced mean and LNA coefficient trajectory.

    Attributes
    ----------
    times : NDArray[np.float64]
        Time points of the trajectory.
    mean : NDArray[np.float64]
        Mean state trajectory, with shape (n_times, 3).
    jacobian : NDArray[np.float64]
        Jacobian matrices along the trajectory, with shape (n_times, 3, 3).
    diffusion : NDArray[np.float64]
        Diffusion matrices along the trajectory, with shape (n_times, 3, 3).
    """

    times: NDArray[np.float64]
    mean: NDArray[np.float64]
    jacobian: NDArray[np.float64]
    diffusion: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate the shapes and properties of the trajectory arrays."""
        # Validate correct shapes
        if self.times.ndim != 1:
            raise ValueError("times must be one-dimensional.")
        if len(self.times) == 0:
            raise ValueError("times cannot be empty.")
        n_times = len(self.times)
        if self.mean.shape != (n_times, 3):
            raise ValueError(f"mean must have shape ({n_times}, 3).")
        if self.jacobian.shape != (n_times, 3, 3):
            raise ValueError(f"jacobian must have shape ({n_times}, 3, 3).")
        if self.diffusion.shape != (n_times, 3, 3):
            raise ValueError(f"diffusion must have shape ({n_times}, 3, 3).")

        # Validate times are finite and strictly increasing
        if not np.all(np.isfinite(self.times)):
            raise ValueError("times must be finite.")
        if not np.all(np.diff(self.times) > 0.0):
            raise ValueError("times must be strictly increasing.")

        # Validate finite entries in mean, jacobian, and diffusion
        if not np.all(np.isfinite(self.mean)):
            raise ValueError("mean must be finite.")
        if not np.all(np.isfinite(self.jacobian)):
            raise ValueError("jacobian must be finite.")
        if not np.all(np.isfinite(self.diffusion)):
            raise ValueError("diffusion must be finite.")

        # Validate that diffusion is symmetric and positive semi-definite
        for index in range(n_times):
            if not np.allclose(
                self.diffusion[index], self.diffusion[index].T, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(f"diffusion at time index {index} is not symmetric.")
            eigenvalues = np.linalg.eigvalsh(self.diffusion[index])
            if np.any(eigenvalues < -1e-12):
                raise ValueError(
                    f"diffusion at time index {index} is not positive semi-definite."
                )


def build_lna_system(
    trajectory: AMETrajectory,
    layout: AMEStateLayout,
    model: ReducedBinaryLNAModel,
) -> LNASystemTrajectory:
    """
    Build the LNA system trajectory from an AME trajectory.

    Parameters
    ----------
    trajectory : AMETrajectory
        Full AME trajectory.
    layout : AMEStateLayout
        Full neighbourhood-resolved AME state layout.
    model : ReducedBinaryLNAModel
        Reduced LNA model for the binary-state dynamics.

    Returns
    -------
    LNASystemTrajectory
        The LNA system trajectory, including mean, Jacobian, and diffusion matrices.
    """
    # Reduce the AME trajectory.
    reduced_trajectory = reduce_ame_trajectory(trajectory=trajectory, layout=layout)

    # Compute Jacobian and diffusion matrices.
    jacobian, diffusion = model.compute_coefficients(
        trajectory=trajectory,
        layout=layout,
        reduced_trajectory=reduced_trajectory,
    )

    return LNASystemTrajectory(
        times=trajectory.times,
        mean=reduced_trajectory.state,
        jacobian=jacobian,
        diffusion=diffusion,
    )
