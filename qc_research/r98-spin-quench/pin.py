"""Independent open XX chain pin from occupied Jordan-Wigner orbitals."""

import json
import platform

import numpy as np
import scipy
from numpy.testing import assert_allclose
from scipy.linalg import eigh_tridiagonal

TIMES = (0.0, 0.125, 0.5, 1.0, 1.5)


def reference(times, length=12):
    """Evolve even-site orbitals at J = 1 and check their density matrices."""
    if length < 2 or length % 2:
        raise ValueError("Half filling needs a positive even length")
    hopping = np.full(length - 1, 0.5)
    energies, modes = eigh_tridiagonal(np.zeros(length), hopping)
    wave_numbers = np.arange(length, 0, -1) * np.pi / (length + 1)
    assert_allclose(energies, np.cos(wave_numbers), atol=1e-12, rtol=0)

    phases = np.exp(-1j * np.outer(times, energies))
    occupied = modes @ (phases[:, :, None] * modes[::2].T)
    # C_ij = <c_j^dagger c_i>, with time on the leading axis.
    density = occupied @ occupied.conj().swapaxes(1, 2)
    h = np.diag(hopping, 1) + np.diag(hopping, -1)
    assert_allclose(density, density.conj().swapaxes(1, 2), atol=1e-12, rtol=0)
    assert_allclose(density @ density, density, atol=1e-12, rtol=0)
    assert_allclose(np.trace(density, axis1=1, axis2=2), length / 2, atol=1e-12, rtol=0)
    assert_allclose(np.einsum("ij,tji->t", h, density), 0, atol=1e-12, rtol=0)

    n = density.diagonal(axis1=1, axis2=2).real
    return {
        "occupation": n,
        "imbalance": 2 * (n[:, ::2] - n[:, 1::2]).sum(axis=1) / length,
        "current": density.diagonal(offset=1, axis1=1, axis2=2).imag,
    }


if __name__ == "__main__":
    dimer = reference(TIMES, length=2)
    assert_allclose(dimer["occupation"][:, 0], np.cos(np.array(TIMES) / 2) ** 2, atol=1e-12, rtol=0)
    assert_allclose(dimer["current"][:, 0], np.sin(TIMES) / 2, atol=1e-12, rtol=0)
    record = {
        "model": "open spin-1/2 XX",
        "length": 12,
        "J": 1.0,
        "initial_up": list(range(0, 12, 2)),
        "times": TIMES,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        **{name: values.tolist() for name, values in reference(TIMES).items()},
    }
    print(json.dumps(record, allow_nan=False))
