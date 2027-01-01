"""Independent full-space spin-ring reference. Run separately from the sector solver."""

import json
import platform
from functools import reduce

import numpy as np

N = 8
COUPLINGS = (1.0, 0.30)
CUTOFF = 1.5
ATOL = 1e-11


def reference():
    """Evaluate the double commutator and the two projected quadratic forms."""
    sx = np.array([[0, 1], [1, 0]]) / 2
    sy = np.array([[0, -1j], [1j, 0]]) / 2
    sz = np.diag([0.5, -0.5])
    identity = np.eye(2)
    h = np.zeros((2**N, 2**N), dtype=complex)
    site_z = np.empty((2**N, N))
    for i in range(N):
        factors = [identity] * N
        factors[i] = sz
        site_z[:, i] = reduce(np.kron, factors).diagonal()
        for distance, coupling in enumerate(COUPLINGS, start=1):
            j = (i + distance) % N
            for spin in (sx, sy, sz):
                factors[i] = factors[j] = spin
                h += coupling * reduce(np.kron, factors)
            factors[j] = identity

    np.testing.assert_array_equal(h.imag, 0)
    np.testing.assert_array_equal(h, h.T)
    h = h.real.copy()
    energies, vectors = np.linalg.eigh(h)
    ground = vectors[:, 0]
    delta = energies - energies[0]
    np.testing.assert_allclose(ground @ ground, 1, atol=ATOL, rtol=0)
    cutoff_distance = np.min(abs(delta - CUTOFF))
    if delta[1] <= ATOL or cutoff_distance <= ATOL:
        raise ValueError("The ground state or cutoff is not isolated")

    q = 2 * np.pi * np.arange(N) / N
    diagonal = site_z @ np.exp(-1j * np.outer(np.arange(N), q)) / np.sqrt(N)
    probes = diagonal * ground[:, None]
    # [F†,[H,F]]_ab = -H_ab |f_a - f_b|² for diagonal F.
    commutator = np.array([-0.5 * ground @ (h * abs(f[:, None] - f) ** 2) @ ground for f in diagonal.T])

    def moments(u):
        norm = (u.conj() * u).sum(axis=0)
        energy = (u.conj() * (h @ u - energies[0] * u)).sum(axis=0)
        np.testing.assert_allclose(energy.imag, 0, atol=ATOL, rtol=0)
        return np.column_stack((norm.real, energy.real))

    full = moments(probes)
    np.testing.assert_allclose(full[:, 1], full[-np.arange(N), 1], atol=ATOL, rtol=0)
    np.testing.assert_allclose(commutator, full[:, 1], atol=ATOL, rtol=0)
    split = delta.searchsorted(CUTOFF, side="right")
    retained, discarded = (moments(basis @ (basis.T @ probes)) for basis in np.split(vectors, [split], axis=1))
    np.testing.assert_allclose(retained + discarded, full, atol=ATOL, rtol=0)
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "N": N,
        "J1": COUPLINGS[0],
        "J2": COUPLINGS[1],
        "cutoff": CUTOFF,
        "ground_energy": energies[0],
        "gap": delta[1],
        "cutoff_distance": cutoff_distance,
        "q": q.tolist(),
        "m0": full[:, 0].tolist(),
        "m1_commutator": commutator.tolist(),
        "retained": retained.tolist(),
        "discarded": discarded.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
