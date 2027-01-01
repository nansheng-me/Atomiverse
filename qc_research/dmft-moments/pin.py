"""Independent augmented-Hamiltonian pin for a single-pole matrix self-energy."""

import json
import platform

import numpy as np

MU = 0.25
BETA = np.pi
H = np.array([[[0.75, 0.25j], [-0.25j, -0.25]], [[0, 0.25], [0.25, 0.5]]])
WEIGHTS = np.array([1, 3])
V = np.array([0.25, 0.125j])
EPSILON = 0.75
INDICES = np.array([0, 1, 2, 15, 23, 31, 47])
POSITIVE = (2 * INDICES + 1) * (np.pi / BETA)
OMEGA = np.concatenate((-POSITIVE[::-1], POSITIVE))
ATOL = 1e-12
MOMENT_ATOL = (1e-11, 1e-10, 1e-8)


def reference(omega=OMEGA, h=H, weights=WEIGHTS, v=V, epsilon=EPSILON, mu=MU):
    """Project the centered extended spectrum onto physical orbitals and verify its first three moments."""
    if np.iscomplexobj(omega):
        raise ValueError("expected a real frequency vector")
    w = np.asarray_chkfinite(omega, dtype=np.float64)[:, None]
    nk, n, _ = h.shape
    p = weights / weights.sum()
    centered = h - mu * np.eye(n)
    extended = np.empty((nk, n + 1, n + 1), dtype=np.complex128)
    extended[:, :n, :n] = centered
    extended[:, :n, n] = v
    extended[:, n, :n] = v.conj()
    extended[:, n, n] = epsilon - mu
    energies, vectors = np.linalg.eigh(extended)
    poles = energies.ravel()
    physical = vectors[:, :n, :] * np.sqrt(p)[:, None, None]
    u = np.ascontiguousarray(physical.transpose(1, 0, 2).reshape(n, -1))

    # Each column carries one pole, including its share of the k weight.
    factors = np.vstack((1 / (1j * w - poles), np.abs(w) / (w**2 + poles**2), poles ** np.arange(3)[:, None]))
    projected = np.einsum("fp,ip,jp->fij", factors, u, u.conj(), optimize=True)
    green, spectral, moments = np.split(projected, [len(w), 2 * len(w)])
    analytic = np.stack(
        (
            np.eye(n),
            np.einsum("k,kij->ij", p, centered),
            np.einsum("k,kij->ij", p, centered @ centered) + np.outer(v, v.conj()),
        )
    )
    np.testing.assert_allclose(moments, analytic, atol=ATOL, rtol=0, equal_nan=False)
    return green, spectral, moments


def pairs(values):
    """Encode a complex array with a final [real, imaginary] axis."""
    return np.stack((values.real, values.imag), axis=-1).tolist()


if __name__ == "__main__":
    green, spectral, moments = reference()
    record = {
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "units": {"energy": "eV", "beta": "1/eV", "G": "1/eV", "spectral": "1/eV", "moments": ["1", "eV", "eV^2"]},
        "complex": ["real", "imaginary"],
        "mu": MU,
        "beta": BETA,
        "H": pairs(H),
        "weights": WEIGHTS.tolist(),
        "V": pairs(V),
        "epsilon": EPSILON,
        "indices": INDICES.tolist(),
        "omega": OMEGA.tolist(),
        "G": pairs(green),
        "spectral": pairs(spectral),
        "moments": pairs(moments),
        "min_eigenvalues": np.linalg.eigvalsh(spectral)[:, 0].tolist(),
        "atol": {
            "block_identities": ATOL,
            "G": ATOL,
            "reflection": ATOL,
            "spectral": ATOL,
            "causality": ATOL,
            "moments": MOMENT_ATOL,
        },
        "rtol": 0,
    }
    print(json.dumps(record, allow_nan=False))
