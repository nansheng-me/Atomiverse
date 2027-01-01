"""Zero-temperature longitudinal dynamics of a periodic eight-site XXZ ring."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.linalg import eigsh, norm

SITES = 8
DELTA = 0.7


@dataclass(frozen=True)
class Response:
    """Weight and real Lanczos coefficients for one longitudinal probe."""

    moment: float
    alpha: tuple[float, ...]
    beta: tuple[float, ...]

    def green(self, z):
        """Evaluate the projected resolvent at scalar or array frequencies."""
        z = np.asarray(z, dtype=np.complex128)
        if not self.alpha:
            return np.zeros_like(z)
        # A tail can have a pole even when the full resolvent is finite.
        numerator, denominator = 1.0, z - self.alpha[-1]
        for j in reversed(range(len(self.beta))):
            scale = np.maximum(abs(numerator), abs(denominator))
            numerator, denominator = numerator / scale, denominator / scale
            numerator, denominator = denominator, (z - self.alpha[j]) * denominator - self.beta[j] ** 2 * numerator
        return self.moment * numerator / denominator

    def szz(self, omega, eta=0.08):
        """Return the unsymmetrized spectrum for positive Lorentzian width eta."""
        if not np.isfinite(eta) or eta <= 0:
            raise ValueError("eta must be finite and positive")
        z = np.asarray(omega, dtype=np.complex128) + 1j * eta
        return -self.green(z).imag / np.pi


class XXZRing:
    """Keep the shifted Hamiltonian and ground state in the total Sz = 0 sector."""

    def __init__(self):
        states = np.array([s for s in range(1 << SITES) if s.bit_count() == SITES // 2])
        bits = 1 << np.arange(SITES)
        self._sz = ((states[:, None] & bits) != 0) - 0.5
        bonds = self._sz * np.roll(self._sz, -1, axis=1)
        rows, sites = np.nonzero(bonds < 0)
        flips = bits | np.roll(bits, -1)
        cols = np.searchsorted(states, states[rows] ^ flips[sites])
        size = len(states)
        h = csr_array((np.full(len(rows), 0.5), (rows, cols)), shape=(size, size))
        diagonal = DELTA * bonds.sum(axis=1)
        h.setdiag(diagonal)

        neel = np.zeros(size)
        neel[np.searchsorted(states, bits[::2].sum())] = 1
        levels, vectors = eigsh(h, k=1, which="SA", v0=neel, tol=1e-13)
        self._energy = levels[0]
        self._ground = vectors[:, 0]
        h.setdiag(diagonal - self._energy)
        self._shifted = h
        self._threshold = 1e-13 * max(1, norm(h, np.inf))

    @property
    def energy(self):
        """Ground energy in exchange units."""
        return self._energy

    @property
    def residual(self):
        """Euclidean norm of the ground-state eigenpair residual."""
        return np.linalg.norm(self._shifted @ self._ground)

    def response(self, q, *, max_steps=None):
        """Project from O_q|0> with optional truncation after max_steps vectors."""
        size = self._ground.size
        steps = size if max_steps is None else max_steps
        if not 1 <= steps <= size:
            raise ValueError(f"max_steps must be between 1 and {size}")
        phase = np.exp(-1j * q * np.arange(SITES))
        probe = (self._sz @ phase) * self._ground / np.sqrt(SITES)
        weight = np.vdot(probe, probe).real
        if weight == 0:
            return Response(0.0, (), ())

        basis = np.empty((steps, size), dtype=np.complex128)
        basis[0] = probe / np.sqrt(weight)
        alpha, beta = [], []
        for j in range(steps):
            v = basis[j]
            residual = self._shifted @ v
            alpha.append(np.vdot(v, residual).real)
            if j + 1 == steps:
                break
            residual -= alpha[j] * v
            if j:
                residual -= beta[-1] * basis[j - 1]
            active = basis[: j + 1]
            for _ in range(2):
                residual -= (active.conj() @ residual) @ active
            length = np.linalg.norm(residual)
            if length <= self._threshold:
                break
            beta.append(length)
            basis[j + 1] = residual / length
        return Response(weight, tuple(alpha), tuple(beta))
