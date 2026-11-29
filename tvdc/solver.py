"""Total Variation deconvolution with Split Bregman (Laplace / Poisson noise)."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft2, rfft2

from .operators import divergence, gradient, laplacian_fft, symmetric_padding

NoiseModel = Literal["laplace", "poisson"]
_NOISE_MODELS = ("laplace", "poisson")


class TVDeconvolution:
    """Total Variation deconvolution using Split Bregman.

    Minimizes ``TV(u) + lamb * F(K u, f)``, where ``F`` is the data fidelity of the chosen noise model.

    Parameters
    ----------
    f : ndarray
        Observed (blurred and noisy) image of shape (height, width).
    kernel : ndarray
        Blur kernel.
    lamb : float
        Fidelity weight lambda. Larger values trust the data more.
    noise : {"laplace", "poisson"}, default="laplace"
        Noise model (case insensitive).
    tol : float or None, default=None
        Stop when ``||u_k - u_{k-1}||_2 < tol``. If None, uses ``||f||_2 / 1000``.
    max_iter : int, default=100
        Maximum number of iterations.
    gamma_1 : float, default=5.0
        Penalty weight of the constraint ``d = grad u``.
    gamma_2 : float, default=8.0
        Penalty weight of the constraint ``z = K u``.

    Attributes
    ----------
    n_iter : int
        Number of iterations performed.
    converged : bool
        Whether the last call reached reached ``tol``.
    history : list of float
        ``||u_k - u_{k-1}||_2`` for every iteration.
    """

    def __init__(
        self,
        f: NDArray[np.float64],
        kernel: NDArray[np.float64],
        lamb: float,
        noise: str = "laplace",
        tol: float | None = None,
        max_iter: int = 100,
        gamma_1: float = 5.0,
        gamma_2: float = 8.0,
    ) -> None:
        noise = noise.lower()
        if noise not in _NOISE_MODELS:
            raise ValueError(f"noise must be one of {_NOISE_MODELS}, got {noise!r}.")
        if f.ndim != 2:
            raise ValueError(f"f must be a 2D grayscale image, got shape {f.shape}.")
        if kernel.ndim != 2:
            raise ValueError(f"kernel must be 2D, got shape {kernel.shape}.")
        if lamb <= 0 or gamma_1 <= 0 or gamma_2 <= 0:
            raise ValueError("lamb, gamma_1 and gamma_2 must be positive.")
        if noise == "poisson" and np.any(f < 0):
            raise ValueError("The Poisson model requires a non-negative image.")

        self.f = np.asarray(f, dtype=np.float64)
        self.kernel = np.asarray(kernel, dtype=np.float64)
        self.m, self.n = self.f.shape
        if self.kernel.shape[0] > 2 * self.m or self.kernel.shape[1] > 2 * self.n:
            raise ValueError("The kernel must not be larger than twice the image.")

        self.lamb = lamb
        self.noise: NoiseModel = noise
        self.tol = float(np.linalg.norm(self.f) / 1000) if tol is None else tol
        self.max_iter = max_iter
        self.gamma_1 = gamma_1
        self.gamma_2 = gamma_2

        padded_shape = (2 * self.m, 2 * self.n)
        self._padded_shape = padded_shape
        self._kernel_fft = rfft2(self._centered_kernel(padded_shape))
        self._kernel_fft_conj = gamma_2 * np.conj(self._kernel_fft)
        self._denominator = gamma_2 * np.abs(
            self._kernel_fft
        ) ** 2 - gamma_1 * laplacian_fft(padded_shape, real_fft=True)

        self.n_iter = 0
        self.converged = False
        self.history: list[float] = []
        self._reset()

    def _centered_kernel(self, padded_shape: tuple[int, int]) -> NDArray[np.float64]:
        """Zero-pad the kernel and move its center to index (0, 0)."""
        kernel_height, kernel_width = self.kernel.shape
        padded = np.zeros(padded_shape, dtype=np.float64)
        padded[:kernel_height, :kernel_width] = self.kernel

        shift = (-((kernel_height - 1) // 2), -((kernel_width - 1) // 2))

        return np.roll(padded, shift, axis=(0, 1))

    def _reset(self) -> None:
        """Initialize all iterates."""
        self.u = self.f.copy()
        self.Ku = self.f.copy()

        self.z = self.f.copy()
        self.z_tilde = self.f.copy()

        self.d = np.zeros((2, self.m, self.n), dtype=np.float64)
        self.d_tilde = np.zeros_like(self.d)

    def _solve_d(self) -> NDArray[np.float64]:
        """Solve the d subproblem and update d_tilde.

        Returns
        -------
        d : ndarray
            The vector field d.
        """
        v = gradient(self.u) + self.d - self.d_tilde
        norm = np.sqrt(np.sum(v**2, axis=0))

        scale = np.zeros_like(norm)
        nonzero = norm > 0
        scale[nonzero] = np.maximum(1.0 - 1.0 / (self.gamma_1 * norm[nonzero]), 0.0)

        d = v * scale
        self.d_tilde = 2 * d - v
        return d

    def _solve_u(self) -> NDArray[np.float64]:
        """Solve the u subproblem and update Ku.

        Returns
        -------
        u : ndarray
            Deconvolved image u.
        """
        numerator = self._kernel_fft_conj * rfft2(symmetric_padding(self.z_tilde))
        numerator -= self.gamma_1 * rfft2(symmetric_padding(divergence(self.d_tilde)))
        fraction = numerator / self._denominator

        Ku_padded = irfft2(self._kernel_fft * fraction, s=self._padded_shape)
        self.Ku = Ku_padded[self.m :, self.n :]

        u_padded = irfft2(fraction, s=self._padded_shape)

        return u_padded[self.m :, self.n :]

    def _solve_z(self) -> NDArray[np.float64]:
        """Solve the z subproblem and update z_tilde.

        Returns
        -------
        z : ndarray
            The variable z converging to Ku.
        """
        if self.noise == "laplace":
            s = self.Ku - self.f + self.z - self.z_tilde
            z = self.f + np.sign(s) * np.maximum(
                np.abs(s) - self.lamb / self.gamma_2, 0.0
            )
        else:  # poisson
            s = self.Ku - self.lamb / self.gamma_2 + self.z - self.z_tilde
            z = s / 2 + np.sqrt((s / 2) ** 2 + self.lamb / self.gamma_2 * self.f)

        self.z_tilde = self.z_tilde + 2 * z - self.z - self.Ku

        return z

    def solve(self) -> NDArray[np.float64]:
        """Run the Split Bregman iterations.

        Returns
        -------
        u : ndarray
            Deconvolved image.
        """
        self._reset()
        self.history = []
        self.converged = False

        for iteration in range(1, self.max_iter + 1):
            prev_u = self.u

            self.d = self._solve_d()
            self.u = self._solve_u()
            self.z = self._solve_z()

            residual = float(np.linalg.norm(prev_u - self.u))
            self.history.append(residual)
            self.n_iter = iteration

            if residual < self.tol:
                self.converged = True
                break

        return self.u


def tv_deconvolve(
    f: NDArray[np.float64],
    kernel: NDArray[np.float64],
    lamb: float,
    noise: str = "laplace",
    **kwargs: float | int | None,
) -> NDArray[np.float64]:
    """Convenience wrapper around :class:`TVDeconvolution`.

    Parameters
    ----------
    f, kernel, lamb, noise
        See :class:`TVDeconvolution`.
    **kwargs
        Extra keyword arguments (``tol``, ``max_iter``, ``gamma_1``,
        ``gamma_2``) forwarded to :class:`TVDeconvolution`.

    Returns
    -------
    u : ndarray
        Deconvolved image.
    """
    return TVDeconvolution(f, kernel, lamb, noise=noise, **kwargs).solve()
