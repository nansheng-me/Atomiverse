"""Full-space Lehmann reference for the eight-spin periodic XXZ ring."""

import json
import platform
from functools import reduce

import numpy as np

SITES = 8
DELTA = 0.7
SZ = np.diag([0.5, -0.5])


class DenseRing:
    """Diagonalize all spin sectors once using explicit tensor products."""

    def __init__(self):
        sx = np.array([[0, 1], [1, 0]]) / 2
        sy = np.array([[0, -1j], [1j, 0]]) / 2
        identity = np.eye(2)
        h = np.zeros((2**SITES, 2**SITES), dtype=complex)
        self._local_z = []
        for j in range(SITES):
            factors = [identity] * SITES
            factors[j] = SZ
            self._local_z.append(reduce(np.kron, factors))
            for spin, coupling in ((sx, 1), (sy, 1), (SZ, DELTA)):
                factors[j] = factors[(j + 1) % SITES] = spin
                h += coupling * reduce(np.kron, factors)

        np.testing.assert_allclose(h, h.conj().T, rtol=0, atol=1e-14)
        np.testing.assert_allclose(h.imag, 0, rtol=0, atol=1e-14)
        self._levels, self._states = np.linalg.eigh(h.real)
        if self.gap <= 1e-12:
            raise ArithmeticError("Expected a unique ground state")

    @property
    def energy(self):
        return self._levels[0]

    @property
    def gap(self):
        return self._levels[1] - self.energy

    def transitions(self, q):
        """Return the direct static moment and every weight, retaining degeneracies."""
        operator = sum(np.exp(-1j * q * j) * spin for j, spin in enumerate(self._local_z)) / np.sqrt(SITES)
        probe = operator @ self._states[:, 0]
        return np.vdot(probe, probe).real, abs(self._states.T @ probe) ** 2

    def green(self, weights, z):
        """Sum the zero-temperature poles at complex frequencies z."""
        excitation = self._levels - self._levels[0]
        return (weights / (np.asarray(z)[..., None] - excitation)).sum(axis=-1)


if __name__ == "__main__":
    ring = DenseRing()
    omega = np.linspace(0, 5, 251)
    eta = 0.08
    samples = []
    for momentum in (np.pi, 3 * np.pi / 4, 0):
        static, strengths = ring.transitions(momentum)
        spectrum = -ring.green(strengths, omega + 1j * eta).imag / np.pi
        samples.append({"q": momentum, "M0": strengths.sum(), "static": static, "Szz_at_1": spectrum[50]})
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "sites": SITES,
                "delta": DELTA,
                "spin": 0.5,
                "J": 1,
                "hbar": 1,
                "temperature": 0,
                "periodic": True,
                "eta": eta,
                "omega": [omega[0], omega[-1], omega.size],
                "E0": ring.energy,
                "gap": ring.gap,
                "samples": samples,
            },
            allow_nan=False,
        )
    )
