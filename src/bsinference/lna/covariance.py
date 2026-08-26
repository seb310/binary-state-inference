"""Module containing the functions and classes for computing the system covariance."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

from bsinference.lna.system import LNASystemTrajectory


@dataclass(frozen=True)
class LNACovarianceTrajectory:
    """
    Class containing times and the covariance matrices along the trajectory.

    Attributes
    ----------
    times : NDArray[np.float64]
        Time points of the trajectory.
    covariance : NDArray[np.float64]
        Covariance matrices along the trajectory. Has shape (n_times, n_states, n_states).
    """

    times: NDArray[np.float64]
    covariance: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate the shapes and properties of the trajectory arrays."""
        # Validate correct shapes
        if self.times.ndim != 1:
            raise ValueError("times must be one-dimensional.")
        if len(self.times) == 0:
            raise ValueError("times cannot be empty.")
        n_times = len(self.times)
        if self.covariance.ndim != 3:
            raise ValueError("covariance must be three-dimensional.")
        if self.covariance.shape[0] != n_times:
            raise ValueError(
                "the first covariance dimension must equal the number of times."
            )
        if self.covariance.shape[1] != self.covariance.shape[2]:
            raise ValueError("covariance matrices must be square.")

        # Validate times are finite and strictly increasing
        if not np.all(np.isfinite(self.times)):
            raise ValueError("times must be finite.")
        if not np.all(np.diff(self.times) > 0.0):
            raise ValueError("times must be strictly increasing.")

        # Validate finite entries in the covariance matrix
        if not np.all(np.isfinite(self.covariance)):
            raise ValueError("covariance matrix must be finite.")

        # Validate that the covariance matrix is symmetric
        for index in range(n_times):
            if not np.allclose(
                self.covariance[index], self.covariance[index].T, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(f"covariance at time index {index} is not symmetric.")
            eigenvalues = np.linalg.eigvalsh(self.covariance[index])
            if np.any(eigenvalues < -1e-12):
                raise ValueError(
                    f"covariance at time index {index} is not positive semi-definite."
                )


def lna_covariance_rhs(
    covariance: NDArray[np.float64],
    jacobian: NDArray[np.float64],
    diffusion: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Pointwise computation of the right-hand side of the Lyapunov equation:
    dC_dt = JC + CJ.T + B.

    Parameters
    ----------
    covariance : NDArray[np.float64]
        Covariance matrix at a fixed time t of shape (n_states, n_states).
    jacobian : NDArray[np.float64]
        Jacobian matrix at a fixed time t of shape (n_states, n_states).
    diffusion : NDArray[np.float64]
        Diffusion matrix at a fixed time t of shape (n_states, n_states).

    Returns
    -------
    NDArray[np.float64]
        The right-hand side of the Lyapunov equation at a fixed time t.
    """

    return jacobian @ covariance + covariance @ jacobian.T + diffusion


def solve_lna_covariance(
    system: LNASystemTrajectory,
    initial_covariance: NDArray[np.float64],
    *,
    method: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> LNACovarianceTrajectory:
    """
    Integrate the covariance equation along an LNA system trajectory.

    Parameters
    ----------
    system : LNASystemTrajectory
        The LNA system trajectory containing times, Jacobian, and diffusion matrices.
    initial_covariance : NDArray[np.float64]
        The initial covariance matrix at the first time point of the trajectory.
    method : str, optional
        The integration method to use. Default is "RK45".
    rtol : float, optional
        The relative tolerance for the solver. Default is 1e-8.
    atol : float, optional
        The absolute tolerance for the solver. Default is 1e-10.

    Returns
    -------
    LNACovarianceTrajectory
        The trajectory of covariance matrices along the specified times, with shape (n_times, n_states, n_states).
    """
    # Extract the number of states from the Jacobian shape
    dimension = system.jacobian.shape[1]

    # Validate the initial covariance shape
    if initial_covariance.shape != (dimension, dimension):
        raise ValueError(
            f"initial_covariance must have shape ({dimension}, {dimension})."
        )

    # Validate that the initial covariance contains finite values
    if not np.all(np.isfinite(initial_covariance)):
        raise ValueError("initial_covariance must contain only finite values.")

    # Validate that the initial covariance is symmetric and positive semi-definite
    if not np.allclose(
        initial_covariance, initial_covariance.T, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("initial_covariance must be symmetric.")
    eigenvalues = np.linalg.eigvalsh(initial_covariance)
    if np.any(eigenvalues < -1e-12):
        raise ValueError("initial_covariance must be positive semi-definite.")

    # If trajectory has only one time point, return the initial covariance directly
    if len(system.times) == 1:
        return LNACovarianceTrajectory(
            times=system.times,
            covariance=initial_covariance[np.newaxis, :, :],
        )

    # Build interpolation functions for Jacobian and diffusion matrices
    jacobian_at = interp1d(
        system.times,
        system.jacobian,
        axis=0,
        kind="linear",
        bounds_error=True,
        assume_sorted=True,
    )

    diffusion_at = interp1d(
        system.times,
        system.diffusion,
        axis=0,
        kind="linear",
        bounds_error=True,
        assume_sorted=True,
    )

    def flattened_rhs(
        time: float,
        covariance_flat: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Compute the right-hand side of the Lyapunov equation in flattened form.

        Parameters
        ----------
        time : float
            The current time point.
        covariance_flat : NDArray[np.float64]
            The flattened covariance matrix at the current time point.

        Returns
        -------
        NDArray[np.float64]
            The flattened right-hand side of the Lyapunov equation at the current time point.
        """
        # Reshape the flattened covariance matrix back to its original shape
        covariance = covariance_flat.reshape(dimension, dimension)

        # Compute the Jacobian and diffusion matrices at the current time
        jacobian = jacobian_at(time)
        diffusion = diffusion_at(time)

        # Compute the right-hand side of the Lyapunov equation
        covariance_derivative = lna_covariance_rhs(
            covariance=covariance,
            jacobian=jacobian,
            diffusion=diffusion,
        )

        return covariance_derivative.ravel()

    # Run solver
    solution = solve_ivp(
        fun=flattened_rhs,
        t_span=(float(system.times[0]), float(system.times[-1])),
        y0=initial_covariance.ravel(),
        t_eval=system.times,
        method=method,
        rtol=rtol,
        atol=atol,
    )

    # Check solver status
    if not solution.success:
        raise RuntimeError(f"Covariance integration failed: {solution.message}")

    # Reshape back to the original covariance shape
    covariance = solution.y.T.reshape(
        len(system.times),
        dimension,
        dimension,
    )

    # Symmetrize
    covariance = 0.5 * (covariance + np.swapaxes(covariance, 1, 2))

    return LNACovarianceTrajectory(
        times=np.asarray(solution.t, dtype=np.float64), covariance=covariance
    )
